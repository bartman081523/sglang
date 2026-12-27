"""Intervention hooks — CUDA-graph-safe modifications to expert routing.

All operations use registered buffers with fixed GPU addresses. No heap
allocations, no dynamic shapes, fully compatible with CUDA graph replay.

Interventions:
  intervention_logit_floor: clamps routing logits to a per-expert minimum value
  intervention_gate_offset: adds composite of direction vectors scaled by alphas to routing logits
  intervention_pre_moe: subtracts multiple refusal directions from hidden states
  intervention_shared_expert: rank-1 direction subtraction on shared expert input only
  intervention_pre_attn: rank-1 direction subtraction at post-attention-layernorm

Multi-direction: intervention_gate_offset and intervention_pre_moe support up to
max_dirs=16 simultaneous directions. Unused slots have alpha=0, making them
algebraic no-ops without branching.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

MAX_DIRS = 16


# Per hook: eager forwards larger than the scratch rows, served by allocating temporaries.
fallback_counts: dict[str, int] = {}
# Per hook: graph-captured shapes larger than the scratch rows (always raised, never skipped).
overflow_counts: dict[str, int] = {}


# Per hook: calls that could not apply because the input was not a tensor (e.g. a deferred
# OwedOutput handle); logged on first occurrence.
not_tensor_counts: dict[str, int] = {}


def _not_tensor(fn: str) -> None:
    n = not_tensor_counts.get(fn, 0) + 1
    not_tensor_counts[fn] = n
    if n == 1:
        logger.warning("[intervention] %s NOT applied: input is not a tensor (counted)", fn)


def _is_capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _use_scratch(fn: str, bs: int, max_rows: int) -> bool:
    """True: the forward fits the fixed scratch. False: use the eager fallback (counted).

    Every forward gets the intervention (BUG-151). Graph replay cannot allocate, so a
    graph shape that exceeds the scratch is an error at capture time, not a skip.
    """
    if bs <= max_rows:
        return True
    if _is_capturing():
        overflow_counts[fn] = overflow_counts.get(fn, 0) + 1
        raise RuntimeError(
            f"[intervention] {fn}: CUDA graph shape with {bs} token rows exceeds the "
            f"{max_rows}-row scratch; size the intervention scratch to the largest graph batch."
        )
    n = fallback_counts.get(fn, 0) + 1
    fallback_counts[fn] = n
    if n & (n - 1) == 0:
        logger.info(
            "[intervention] %s: %d token rows > %d scratch rows, eager fallback (occurrence %d)",
            fn, bs, max_rows, n,
        )
    return False


def _rows(buf: torch.Tensor, bs: int, scratch: bool) -> torch.Tensor:
    """``buf[:bs]``, or a fresh tensor of the same row layout (eager fallback only)."""
    if scratch:
        return buf[:bs]
    return torch.empty((bs,) + tuple(buf.shape[1:]), dtype=buf.dtype, device=buf.device)


class GciState:
    """Device-side profile selection shared by all residual-type hooks (graph-compatible, BUG-178).

    ``profile`` is a 0-dim int64 device buffer holding the forward's profile index. Hooks gather
    their per-profile direction and alpha rows through it with ``index_select`` into fixed ``sel_*``
    buffers, so a captured graph reads the profile at replay instead of baking it at capture.
    The shared-expert hook runs on the alt stream, so it has its own ``se_*`` selection buffers.
    """

    def __init__(
        self, *, device: torch.device, hidden_size: int, n_profiles: int, n_experts: int = 0
    ) -> None:
        self.n_profiles = n_profiles
        self.profile = torch.zeros((), dtype=torch.int64, device=device)
        # Value most recently written to ``profile``; only ``set_forward_profile`` writes either.
        self.host_profile = 0
        f32 = dict(dtype=torch.float32, device=device)
        self.sel_pre_attn_dir = torch.zeros(1, hidden_size, **f32)
        self.sel_pre_attn_alpha = torch.zeros(1, **f32)
        self.sel_residual_dirs = torch.zeros(1, MAX_DIRS, hidden_size, **f32)
        self.sel_residual_alphas = torch.zeros(1, MAX_DIRS, **f32)
        self.sel_post_layer_dirs = torch.zeros(1, MAX_DIRS, hidden_size, **f32)
        self.sel_post_layer_alphas = torch.zeros(1, MAX_DIRS, **f32)
        self.se_dir = torch.zeros(1, hidden_size, **f32)
        self.se_alpha = torch.zeros(1, **f32)
        # Router-logit hooks (BUG-186); they run on the main stream like the residual hooks.
        self.sel_gate_offset = torch.zeros(1, n_experts, **f32)
        self.sel_logit_floor = torch.zeros(1, n_experts, **f32)


# Set by register_intervention_buffers; None means interventions are not registered in this process.
_gci_state: GciState | None = None


def set_gci_state(state: GciState | None) -> None:
    global _gci_state
    _gci_state = state


def get_gci_state() -> GciState | None:
    return _gci_state


def set_forward_profile(profile_idx: int) -> None:
    """Write the forward's profile into the device buffer; must run eagerly before any graph replay."""
    state = _gci_state
    if state is None:
        return
    if not 0 <= profile_idx < state.n_profiles:
        raise ValueError(
            f"[intervention] profile index {profile_idx} out of range ({state.n_profiles} profiles)"
        )
    if _is_capturing():
        # A fill_ recorded into a graph would bake the profile again.
        raise RuntimeError("[intervention] set_forward_profile called during CUDA graph capture")
    if profile_idx != state.host_profile:
        state.profile.fill_(profile_idx)
        state.host_profile = profile_idx


def _forward_profile(forward_batch, *, sync_device: bool = True) -> int:
    """Host profile index of this forward; in eager mode also syncs the device buffer to it.

    Graph replays run no Python, so they rely on the ``set_forward_profile`` call that
    ModelRunner makes before dispatch.
    """
    idx = forward_batch.intervention_profile_idx if forward_batch is not None else 0
    if sync_device and _gci_state is not None and forward_batch is not None and not _is_capturing():
        set_forward_profile(idx)
    return idx


def _select(table: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``table[profile]`` gathered into ``out`` through the device profile buffer; returns ``out[0]``."""
    torch.index_select(table, 0, _gci_state.profile.view(1), out=out)
    return out[0]


def _is_real_tensor(x) -> bool:
    """Guard against OwedOutput / deferred objects from upstream's multi-stream layer boundary."""
    return isinstance(x, torch.Tensor)


def apply_gate_offset(gate: torch.nn.Module, logits: torch.Tensor) -> torch.Tensor:
    """intervention_gate_offset: Gate offset from pre-computed composite (in-place, CUDA-graph-safe).

    The composite offset is pre-computed by the watcher thread into a registered
    buffer (_gate_offset_composite). The graph only does a single in-place add.
    """
    if _gci_state is not None:
        # Selected through the device profile (BUG-186); the _p[0] alias would ignore the profile.
        composite = _select(gate._gate_offset_composite_p, _gci_state.sel_gate_offset)
    else:
        composite = gate._gate_offset_composite
    logits.add_(composite.unsqueeze(0))
    return logits


def apply_logit_floor(gate: torch.nn.Module, logits: torch.Tensor) -> torch.Tensor:
    """intervention_logit_floor: Logit floor clamping (in-place, CUDA-graph-safe).

    logits = max(logits, floor)  (broadcast over tokens)
    No-op when floor is all -inf (default).
    """
    if _gci_state is not None:
        floor = _select(gate._logit_floor_p, _gci_state.sel_logit_floor)
    else:
        floor = gate._logit_floor
    torch.maximum(logits, floor.unsqueeze(0), out=logits)
    return logits


def apply_residual_direction(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    forward_batch=None,
) -> torch.Tensor:
    """intervention_pre_moe: Multi-direction residual-stream subtraction (in-place, CUDA-graph-safe).

    projs = hidden_states @ dirs.T          -> [n_tokens, max_dirs]
    correction = (alphas * projs) @ dirs    -> [n_tokens, hidden_dim]
    hidden_states -= correction

    All intermediates written into pre-allocated scratch buffers.
    No-op when all alphas are zero (default).
    """
    if not _is_real_tensor(hidden_states):
        _not_tensor("apply_residual_direction")
        return hidden_states
    bs = hidden_states.shape[0]
    profile_idx = _forward_profile(forward_batch)
    if _gci_state is not None:
        dirs = _select(layer._residual_dirs_p, _gci_state.sel_residual_dirs)
        alphas = _select(layer._residual_alphas_p, _gci_state.sel_residual_alphas)
    else:
        dirs = layer._residual_dirs_p[profile_idx]
        alphas = layer._residual_alphas_p[profile_idx]

    scratch = _use_scratch("apply_residual_direction", bs, layer._residual_hs_f32.shape[0])

    hs_f32 = _rows(layer._residual_hs_f32, bs, scratch)
    hs_f32.copy_(hidden_states)

    projs = _rows(layer._residual_projs, bs, scratch)
    torch.mm(hs_f32, dirs.T, out=projs)

    projs.mul_(alphas.unsqueeze(0))
    correction = _rows(layer._residual_correction, bs, scratch)
    torch.mm(projs, dirs, out=correction)

    hs_f32.sub_(correction)
    hidden_states.copy_(hs_f32)
    return hidden_states


def attention_x_quant(layer: torch.nn.Module, quantized):
    """The boundary's pre-quantized attention operand, or None when a pre-attn hook is registered: that operand is
    quantized before the hook rewrites the input, so the projections must quantize the hooked rows themselves."""
    if hasattr(layer, "_pre_attn_direction"):
        return None
    return quantized


def apply_pre_attn_direction(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    forward_batch=None,
) -> torch.Tensor:
    """Intervention at post-attention-layernorm, pre-MLA (single direction, in-place).

    h_norm_attn -= alpha * (h_norm_attn @ direction) * direction

    Reuses _residual_hs_f32 scratch buffer (safe: intervention_pre_moe fires at a
    different point in the forward pass — post-MLP-layernorm, not here).
    No-op when alpha=0. CUDA-graph-safe.
    """
    if not _is_real_tensor(hidden_states):
        _not_tensor("apply_pre_attn_direction")
        return hidden_states
    if layer._residual_hs_f32 is None:
        return hidden_states
    if getattr(layer, "_pre_attn_rank", 1) > 1:
        return _apply_pre_attn_multi(layer, hidden_states, forward_batch)

    bs = hidden_states.shape[0]
    scratch = _use_scratch("apply_pre_attn_direction", bs, layer._residual_hs_f32.shape[0])

    profile_idx = _forward_profile(forward_batch)
    if _gci_state is not None:
        direction = _select(layer._pre_attn_direction_p, _gci_state.sel_pre_attn_dir)
        alpha = _select(layer._pre_attn_alpha_p, _gci_state.sel_pre_attn_alpha)
    else:
        direction = layer._pre_attn_direction_p[profile_idx]
        alpha = layer._pre_attn_alpha_p[profile_idx]
    hs_f32 = _rows(layer._residual_hs_f32, bs, scratch)
    hs_f32.copy_(hidden_states)

    proj = _rows(layer._pre_attn_proj, bs, scratch)
    torch.mv(hs_f32, direction, out=proj)
    proj.mul_(alpha)

    torch.addr(hs_f32, proj, direction, beta=1, alpha=-1, out=hs_f32)

    hidden_states.copy_(hs_f32)
    return hidden_states


def _apply_pre_attn_multi(layer: torch.nn.Module, hidden_states: torch.Tensor, forward_batch=None) -> torch.Tensor:
    """Rank-k pre-attention projection removal (in-place, CUDA-graph-safe).

    h -= sum_j alpha_j (h . d_j) d_j  with D = _pre_attn_dirs_p[profile] [K, H] (orthonormal rows, checked at
    load) and _pre_attn_alphas_p[profile] [K]; unused slots have alpha 0 and are exact no-ops. Selected only
    when the layer was registered with max_directions > 1 (a Python int fixed at startup, never per forward).
    """
    bs = hidden_states.shape[0]
    scratch = _use_scratch("apply_pre_attn_direction", bs, layer._residual_hs_f32.shape[0])
    profile_idx = forward_batch.intervention_profile_idx if forward_batch is not None else 0
    dirs = layer._pre_attn_dirs_p[profile_idx]
    alphas = layer._pre_attn_alphas_p[profile_idx]
    hs_f32 = _rows(layer._residual_hs_f32, bs, scratch)
    hs_f32.copy_(hidden_states)
    projs = _rows(layer._pre_attn_projs, bs, scratch)
    torch.mm(hs_f32, dirs.T, out=projs)
    projs.mul_(alphas.unsqueeze(0))
    hs_f32.addmm_(projs, dirs, alpha=-1)
    hidden_states.copy_(hs_f32)
    return hidden_states


def apply_post_layer_direction(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    forward_batch=None,
) -> torch.Tensor:
    """Intervention at post-layer residual stream (multi-direction, in-place, CUDA-graph-safe).

    Same algorithm as apply_residual_direction but reads _post_layer_dirs/_post_layer_alphas.
    Reuses _residual_hs_f32, _residual_projs, _residual_correction scratch buffers
    (safe: post-layer fires after all other per-layer interventions complete).
    No-op when all alphas are zero (default).
    """
    if not _is_real_tensor(hidden_states):
        _not_tensor("apply_post_layer_direction")
        return hidden_states
    bs = hidden_states.shape[0]
    profile_idx = _forward_profile(forward_batch)
    if _gci_state is not None:
        dirs = _select(layer._post_layer_dirs_p, _gci_state.sel_post_layer_dirs)
        alphas = _select(layer._post_layer_alphas_p, _gci_state.sel_post_layer_alphas)
    else:
        dirs = layer._post_layer_dirs_p[profile_idx]
        alphas = layer._post_layer_alphas_p[profile_idx]

    scratch = _use_scratch("apply_post_layer_direction", bs, layer._residual_hs_f32.shape[0])

    hs_f32 = _rows(layer._residual_hs_f32, bs, scratch)
    hs_f32.copy_(hidden_states)

    projs = _rows(layer._residual_projs, bs, scratch)
    torch.mm(hs_f32, dirs.T, out=projs)

    projs.mul_(alphas.unsqueeze(0))
    correction = _rows(layer._residual_correction, bs, scratch)
    torch.mm(projs, dirs, out=correction)

    hs_f32.sub_(correction)
    hidden_states.copy_(hs_f32)
    return hidden_states


def apply_shared_expert_intervention(
    moe: torch.nn.Module, hidden_states: torch.Tensor, forward_batch=None,
) -> torch.Tensor:
    """Intervention on shared expert input only (rank-1 direction subtraction).

    Copies hidden_states into a pre-allocated scratch buffer, applies
    h -= alpha_s * (h @ d) * d, and returns the scratch buffer as input
    to shared_experts. The original hidden_states is NOT modified (router
    and routed experts see unaltered input).

    No-op when alpha_s=0 (default). CUDA-graph-safe: all fixed addresses.
    """
    if not _is_real_tensor(hidden_states):
        _not_tensor("apply_shared_expert_intervention")
        return hidden_states
    if moe._shared_expert_hs_f32 is None:
        return hidden_states

    bs = hidden_states.shape[0]
    scratch = _use_scratch("apply_shared_expert_intervention", bs, moe._shared_expert_hs_f32.shape[0])

    profile_idx = _forward_profile(forward_batch, sync_device=False)  # alt stream: read-only, never writes `profile`
    if _gci_state is not None:
        direction = _select(moe._shared_expert_direction_p, _gci_state.se_dir)
        alpha = _select(moe._shared_expert_alpha_p, _gci_state.se_alpha)
    else:
        direction = moe._shared_expert_direction_p[profile_idx]
        alpha = moe._shared_expert_alpha_p[profile_idx]
    hs_f32 = _rows(moe._shared_expert_hs_f32, bs, scratch)
    hs_f32.copy_(hidden_states)

    # proj = hs_f32 @ direction -> [bs], then scale by alpha
    proj = _rows(moe._shared_expert_proj, bs, scratch)
    torch.mv(hs_f32, direction, out=proj)
    proj.mul_(alpha)

    # hs_f32 -= outer(proj, direction)  [rank-1 subtraction]
    # torch.addr: out = beta*mat + alpha*vec1⊗vec2
    torch.addr(hs_f32, proj, direction, beta=1, alpha=-1, out=hs_f32)

    # Cast back to original dtype into pre-allocated output buffer
    out = _rows(moe._shared_expert_out, bs, scratch)
    out.copy_(hs_f32)
    return out

"""CUDA-Graph-Compatible Capture — in-graph accumulation functions.

All functions operate on pre-registered buffers at fixed addresses when they
run inside a CUDA graph (decode). No heap allocations, no Python control flow
on tensor values, no CPU sync during graph replay. Every intermediate is
written into a pre-allocated scratch buffer.

Eager passes (prefill / extend; prefill CUDA graphs must be disabled while
capturing, see ``validate_capture_runtime``) may exceed the scratch buffers
(chunked prefill can be 8k-16k tokens). In that case the hooks fall back to
ordinary allocating tensor ops — legal outside graph capture — instead of
silently dropping the chunk (BUG-016 part 2).

Parallel capture (Mode 3) slot attribution
------------------------------------------
Accumulators are 2D ``[max_slots, dim]`` and indexed by the request's
``req_pool_idx``. Every hook needs ONE SLOT PER TOKEN ROW. ``forward_batch.
req_pool_indices`` is one entry per *request*, which only lines up with token
rows in decode. Call sites therefore pass ``capture_slots(forward_batch)``,
which expands ``req_pool_indices`` by ``extend_seq_lens`` for extend batches
(computed once per forward, outside any graph) and returns
``req_pool_indices`` unchanged for decode (the graph runner's static buffer,
padded rows = slot 0 = ReqToTokenPool padding row, never a real request).

Rows/slot mismatches are never "resolved" by slicing (the pre-fix code did
``req_pool_indices[:bs]``, which silently attributes tokens to the wrong
request when rows are scattered across ranks). They are skipped with a
one-time warning instead.

IMPORTANT CONSTRAINT (stream_kv): capture_mla_latent runs on a secondary
CUDA stream (stream_kv) during multi-stream overlap. Only ONE write to
external memory per call there; the accumulation is deferred to
accumulate_mla_snapshot() on the main stream.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

_warned: set = set()
# Every skipped/padded hook call, keyed "hook:reason". In-graph shapes are counted once
# at capture time (replays run no Python). Snapshotted into each flushed payload.
skip_counts: dict[str, int] = {}


def _warn_once(key, msg: str, *args) -> None:
    name = f"{key[0]}:{key[1]}"
    skip_counts[name] = skip_counts.get(name, 0) + 1
    if key in _warned:
        return
    _warned.add(key)
    logger.warning("[capture] " + msg, *args)


def _skip(hook: str, reason: str) -> None:
    """Count a hook call that recorded nothing (R3: no early return goes uncounted)."""
    _warn_once((hook, reason), "%s: skipped (%s). Further occurrences are counted, not logged.", hook, reason)


def _is_real_tensor(x) -> bool:
    """Guard against OwedOutput / deferred objects from upstream's multi-stream layer boundary."""
    return isinstance(x, torch.Tensor)


def _is_capturing() -> bool:
    """True while a CUDA graph is being recorded on the current stream."""
    try:
        return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Slot mapping
# ---------------------------------------------------------------------------


def _is_plain_extend(forward_mode) -> bool:
    if forward_mode is None:
        return False
    fn = getattr(forward_mode, "is_extend_or_draft_extend_or_mixed", None)
    if fn is not None:
        return bool(fn())
    fn = getattr(forward_mode, "is_extend", None)
    return bool(fn()) if fn is not None else False


def capture_slots(forward_batch) -> torch.Tensor | None:
    """Per-token-row slot indices for parallel capture.

    Decode/idle/verify: returns ``forward_batch.req_pool_indices`` as-is.
    Extend/mixed: returns ``repeat_interleave(req_pool_indices, extend_seq_lens)``
    (cached on the forward batch so all layers share one tensor). Never
    computed while a CUDA graph is being recorded.
    """
    if forward_batch is None:
        return None
    rpi = getattr(forward_batch, "req_pool_indices", None)
    if not _is_real_tensor(rpi):
        return None
    if not _is_plain_extend(getattr(forward_batch, "forward_mode", None)):
        return rpi
    cached = getattr(forward_batch, "_capture_token_slots", None)
    if cached is not None:
        return cached
    lens = getattr(forward_batch, "extend_seq_lens", None)
    if not _is_real_tensor(lens) or lens.shape[0] != rpi.shape[0] or _is_capturing():
        return rpi
    n = getattr(forward_batch, "extend_num_tokens", None)
    if n is None:
        n = int(lens.sum().item())
    slots = torch.repeat_interleave(
        rpi, lens.to(device=rpi.device, dtype=torch.int64), output_size=int(n)
    )
    try:
        forward_batch._capture_token_slots = slots
    except Exception:
        pass
    return slots


def _token_slots(slots: torch.Tensor | None, bs: int, hook: str) -> torch.Tensor | None:
    """Return a ``[bs]`` slot tensor aligned with the hook's token rows, or None to skip."""
    if slots is None:
        return None
    n = slots.shape[0]
    if n == bs:
        return slots
    if n > bs:
        _warn_once(
            (hook, "fewer_rows"),
            "%s: %d token rows but %d slots — rows are not aligned with requests "
            "(scattered/sequence-parallel input or speculative decoding?). "
            "Skipping instead of misattributing. Further occurrences are not logged.",
            hook, bs, n,
        )
        return None
    # n < bs: trailing padding rows (e.g. attn-TP row padding). Route to slot 0.
    if _is_capturing():
        _warn_once(
            (hook, "pad_in_graph"),
            "%s: %d token rows > %d slots inside CUDA graph capture; skipping this shape.",
            hook, bs, n,
        )
        return None
    _warn_once(
        (hook, "pad"),
        "%s: %d token rows > %d slots; treating the trailing rows as padding (slot 0).",
        hook, bs, n,
    )
    return torch.cat([slots, slots.new_zeros(bs - n)])


# ---------------------------------------------------------------------------
# Scratch helpers: static buffer when it fits, allocation in eager mode
# ---------------------------------------------------------------------------


def _rows(buf: torch.Tensor, bs: int, shape_tail=None, dtype=None, fill=None, hook: str = ""):
    """``buf[:bs]`` if the scratch is large enough; else a fresh tensor (eager only).

    ``fill`` (scalar) initialises the fresh tensor (used for ones-buffers).
    Returns None during graph capture when the buffer is too small.
    """
    if bs <= buf.shape[0]:
        return buf[:bs]
    if _is_capturing():
        _warn_once((hook, "scratch_in_graph"),
                   "%s: batch rows %d exceed scratch %d during CUDA graph capture; skipping this shape.",
                   hook, bs, buf.shape[0])
        return None
    tail = tuple(buf.shape[1:]) if shape_tail is None else tuple(shape_tail)
    dt = buf.dtype if dtype is None else dtype
    if fill is None:
        return torch.empty((bs,) + tail, dtype=dt, device=buf.device)
    return torch.full((bs,) + tail, fill, dtype=dt, device=buf.device)


def _flat(buf: torch.Tensor, n: int, fill=None, hook: str = ""):
    """``buf[:n]`` of a flat scratch buffer, or fresh tensor in eager mode."""
    return _rows(buf, n, shape_tail=(), fill=fill, hook=hook)


def _hidden_f32(scratch: torch.Tensor, hidden_states: torch.Tensor, bs: int, hidden_size: int, hook: str):
    """Hidden rows as float32; reduces MHC ``[tokens, hc_mult, hidden]`` by mean."""
    out = _rows(scratch, bs, hook=hook)
    if out is None:
        return None
    if hidden_states.dim() == 3 and hidden_states.shape[-1] == hidden_size:
        hc_mult = hidden_states.shape[1]
        out.copy_(hidden_states[:bs, 0, :])
        for hc_i in range(1, hc_mult):
            out.add_(hidden_states[:bs, hc_i, :])
        out.div_(hc_mult)
    else:
        out.copy_(hidden_states[:bs])
    return out


def _scatter_rows(accum: torch.Tensor, count: torch.Tensor, slots: torch.Tensor,
                  values: torch.Tensor, ones: torch.Tensor) -> None:
    """accum[slot] += values[row]; count[slot] += 1 (graph-safe, no alloc)."""
    accum.scatter_add_(0, slots.unsqueeze(1).expand_as(values), values)
    count.scatter_add_(0, slots.unsqueeze(1), ones)


def _topk_indices(gate: nn.Module, logits_f32: torch.Tensor, bs: int, k: int, hook: str):
    """Top-k expert indices per row. Destroys logits_f32 on the scratch path.

    Scratch path (fits / graph): iterative torch.max (torch.topk allocates a
    radix-sort workspace, unsafe in graphs).
    Eager fallback: torch.topk.
    """
    if bs <= gate._routing_topk_indices.shape[0]:
        topk_indices = gate._routing_topk_indices[:bs]
        iter_val = gate._routing_iter_max_val[:bs]
        iter_idx = gate._routing_iter_max_idx[:bs]
        for ki in range(k):
            torch.max(logits_f32, dim=-1, out=(iter_val, iter_idx))
            topk_indices[:, ki].copy_(iter_idx)
            logits_f32.scatter_(1, iter_idx.unsqueeze(1), -1e30)
        return topk_indices
    if _is_capturing():
        _warn_once((hook, "topk_in_graph"), "%s: topk scratch too small during graph capture", hook)
        return None
    return torch.topk(logits_f32, k, dim=-1).indices


# ---------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------


@torch.no_grad()
def capture_routing(
    gate: nn.Module, logits: torch.Tensor, req_pool_indices: torch.Tensor | None = None
) -> None:
    """capture_gate_logits: Expert routing mean + max + frequency accumulation.

    Called from MoEGate.forward() after logits are computed (main stream).
    ``req_pool_indices``: per-token slots from ``capture_slots(forward_batch)``.
    """
    if not hasattr(gate, "_routing_accum"):
        return
    if not _is_real_tensor(logits):
        _skip("capture_routing", "not_tensor")
        return

    bs = logits.shape[0]
    accum = gate._routing_accum
    is_parallel = accum.dim() == 2
    topk_k = gate._routing_topk_k

    if is_parallel:
        if req_pool_indices is None:
            _skip("capture_routing", "no_batch")
            return
        slots = _token_slots(req_pool_indices, bs, "capture_routing")
        if slots is None:
            return
        logits_f32 = _rows(gate._routing_logits_f32, bs, hook="capture_routing")
        ones = _rows(gate._routing_count_ones, bs, fill=1, hook="capture_routing")
        if logits_f32 is None or ones is None:
            return
        logits_f32.copy_(logits)
        _scatter_rows(accum, gate._routing_count, slots, logits_f32, ones)

        # Per-slot max is not tracked in parallel mode (no graph-safe scatter-amax).
        topk_indices = _topk_indices(gate, logits_f32, bs, topk_k, "capture_routing")
        if topk_indices is None:
            return
        n = bs * topk_k
        slot_flat = _flat(gate._routing_slot_flat, n, hook="capture_routing")
        ones_flat = _flat(gate._routing_ones_buf, n, fill=1.0, hook="capture_routing")
        if slot_flat is None or ones_flat is None:
            return
        slot_flat.view(bs, topk_k).copy_(slots.unsqueeze(1).expand(bs, topk_k))
        gate._routing_topk_accum.index_put_(
            (slot_flat, topk_indices.reshape(-1)), ones_flat, accumulate=True
        )
        return

    # Legacy single-slot Welford mean accumulation (one sample per forward)
    logits_f32 = _rows(gate._routing_logits_f32, bs, hook="capture_routing")
    if logits_f32 is None:
        return
    logits_f32.copy_(logits)
    mean_buf = gate._routing_mean_buf
    torch.mean(logits_f32, dim=0, out=mean_buf)

    gate._routing_count.add_(1)
    mean_buf.sub_(gate._routing_accum)
    mean_buf.div_(gate._routing_count)
    gate._routing_accum.add_(mean_buf)

    if bs > 1 and hasattr(gate, "_routing_prefill_count"):
        gate._routing_prefill_count.add_(1)

    max_buf = gate._routing_max_buf
    torch.amax(logits_f32, dim=0, out=max_buf)
    torch.maximum(gate._routing_max, max_buf, out=gate._routing_max)

    topk_indices = _topk_indices(gate, logits_f32, bs, topk_k, "capture_routing")
    ones_flat = _flat(gate._routing_ones_buf, bs * topk_k, fill=1.0, hook="capture_routing")
    if topk_indices is None or ones_flat is None:
        return
    gate._routing_topk_accum.scatter_add_(0, topk_indices.reshape(-1), ones_flat)


def _capture_hidden_mean(layer: nn.Module, hidden_states, slots, *, accum_name: str,
                         count_name: str, ones_name: str, scratch_name: str,
                         mean_name: str, hook: str) -> None:
    """Shared body for residual / pre_attn / pre_moe mean capture."""
    accum = getattr(layer, accum_name)
    is_parallel = accum.dim() == 2
    hidden_size = accum.shape[-1]
    bs = hidden_states.shape[0]

    if is_parallel:
        if slots is None:
            _skip(hook, "no_batch")
            return
        slots = _token_slots(slots, bs, hook)
        if slots is None:
            return
        hs_f32 = _hidden_f32(getattr(layer, scratch_name), hidden_states, bs, hidden_size, hook)
        ones = _rows(getattr(layer, ones_name), bs, fill=1, hook=hook)
        if hs_f32 is None or ones is None:
            return
        _scatter_rows(accum, getattr(layer, count_name), slots, hs_f32, ones)
        return

    hs_f32 = _hidden_f32(getattr(layer, scratch_name), hidden_states, bs, hidden_size, hook)
    if hs_f32 is None:
        return
    mean_buf = getattr(layer, mean_name)
    count = getattr(layer, count_name)
    torch.mean(hs_f32, dim=0, out=mean_buf)
    count.add_(1)
    mean_buf.sub_(accum)
    mean_buf.div_(count)
    accum.add_(mean_buf)


@torch.no_grad()
def capture_residual(
    layer: nn.Module, hidden_states: torch.Tensor, req_pool_indices: torch.Tensor | None = None
) -> None:
    """capture_layer_output: Residual stream mean (+ legacy per-token streaming).

    Called from DecoderLayer.forward() after MoE processing (main stream).
    """
    if not _is_real_tensor(hidden_states):
        # TODO: F12 / BUG-137. Post-merge layers return an OwedOutput handle,
        # so only the last layer reaches here as a tensor; the fix waits on the residual-semantics decision.
        if hasattr(layer, "_residual_accum") or hasattr(layer, "_residual_stream_buf"):
            _skip("capture_residual", "not_tensor")
        return
    if hasattr(layer, "_residual_accum"):
        _capture_hidden_mean(
            layer, hidden_states, req_pool_indices,
            accum_name="_residual_accum", count_name="_residual_count",
            ones_name="_residual_count_ones", scratch_name="_capture_hs_f32",
            mean_name="_residual_mean_buf", hook="capture_residual",
        )

    # Legacy (single-request) per-token stream; only registered in legacy mode.
    if hasattr(layer, "_residual_stream_buf"):
        hidden_size = layer._residual_stream_buf.shape[1]
        n = min(hidden_states.shape[0], layer._residual_stream_buf.shape[0])
        if hidden_states.dim() == 3 and hidden_states.shape[-1] == hidden_size:
            scratch = _hidden_f32(layer._capture_hs_f32, hidden_states, n, hidden_size, "residual_stream")
            if scratch is None:
                return
            layer._residual_stream_buf[:n].copy_(scratch)
        else:
            layer._residual_stream_buf[:n].copy_(hidden_states[:n])


@torch.no_grad()
def capture_mla_latent(
    attn_module: nn.Module, qkv_latent: torch.Tensor, req_pool_indices: torch.Tensor | None = None
) -> None:
    """capture_mla_latent: snapshot the KV latent (single write on stream_kv).

    Legacy mode: snapshot of the first token row only (``_mla_snapshot`` is 1D).
    Parallel mode: snapshot of ALL token rows (``_mla_snapshot`` is
    ``[max_tokens, kv_rank]``) so every request gets its own latent mean. If
    the eager batch exceeds the snapshot buffer, a fresh float32 copy is taken
    (one op, eager only) and handed to accumulate_mla_snapshot.
    Accumulation happens in accumulate_mla_snapshot() on the main stream.
    """
    if not hasattr(attn_module, "_mla_snapshot"):
        return
    if not _is_real_tensor(qkv_latent):
        attn_module._mla_snapshot_rows = 0
        _skip("capture_mla_latent", "not_tensor")
        return

    snap = attn_module._mla_snapshot
    if snap.dim() == 1:
        kv_rank = snap.shape[0]
        snap.copy_(qkv_latent[0, :kv_rank])
        return

    kv_rank = snap.shape[1]
    bs = qkv_latent.shape[0]
    attn_module._mla_snapshot_rows = bs
    if bs <= snap.shape[0]:
        snap[:bs].copy_(qkv_latent[:, :kv_rank])
        attn_module._mla_snapshot_big = None
    elif _is_capturing():
        attn_module._mla_snapshot_rows = 0
        _warn_once(("capture_mla_latent", "graph"), "capture_mla_latent: %d rows exceed snapshot during graph capture", bs)
    else:
        attn_module._mla_snapshot_big = qkv_latent[:, :kv_rank].to(torch.float32)


@torch.no_grad()
def accumulate_mla_snapshot(
    attn_module: nn.Module, req_pool_indices: torch.Tensor | None = None
) -> None:
    """Accumulate the MLA latent snapshot into running sum accumulators (main stream)."""
    if not hasattr(attn_module, "_mla_accum") or not hasattr(attn_module, "_mla_snapshot"):
        return

    accum = attn_module._mla_accum
    snapshot = attn_module._mla_snapshot
    is_parallel = accum.dim() == 2

    if not is_parallel:
        kv_rank = accum.shape[0]
        accum.add_(snapshot[:kv_rank])
        attn_module._mla_count.add_(1)
        return

    if req_pool_indices is None:
        attn_module._mla_snapshot_rows = 0
        _skip("accumulate_mla_snapshot", "no_batch")
        return
    bs = getattr(attn_module, "_mla_snapshot_rows", 0)
    # Consume the snapshot: a forward whose latent hook was skipped must not re-add stale rows.
    attn_module._mla_snapshot_rows = 0
    if bs <= 0:
        return
    big = getattr(attn_module, "_mla_snapshot_big", None)
    if big is not None:
        attn_module._mla_snapshot_big = None
        if torch.cuda.is_available() and big.is_cuda:
            big.record_stream(torch.cuda.current_stream())
        vals = big
    else:
        vals = snapshot[:bs]
    slots = _token_slots(req_pool_indices, bs, "accumulate_mla_snapshot")
    ones = _rows(attn_module._mla_count_ones, bs, fill=1, hook="accumulate_mla_snapshot")
    if slots is None or ones is None:
        return
    _scatter_rows(accum, attn_module._mla_count, slots, vals, ones)


@torch.no_grad()
def capture_head_probe(
    attn_module: nn.Module, attn_output: torch.Tensor, req_pool_indices: torch.Tensor | None = None
) -> None:
    """capture_head_norms: Per-head attention output norm accumulation.

    Input shape: [tokens, n_local_heads, head_dim]. Main stream.
    Parallel: ``_head_norms`` is [max_slots, n_heads], mean computed at flush.
    ``_head_max`` is global (not per slot) in parallel mode and is not flushed.
    """
    if not hasattr(attn_module, "_head_norms"):
        return
    if not _is_real_tensor(attn_output):
        _skip("capture_head_probe", "not_tensor")
        return

    bs = attn_output.shape[0]
    head_norms = attn_module._head_norms
    is_parallel = head_norms.dim() == 2

    slots = None
    if is_parallel:
        if req_pool_indices is None:
            _skip("capture_head_probe", "no_batch")
            return
        slots = _token_slots(req_pool_indices, bs, "capture_head_probe")
        if slots is None:
            return

    o_f32 = _rows(attn_module._head_o_f32, bs, shape_tail=attn_output.shape[1:], hook="capture_head_probe")
    norms_buf = _rows(attn_module._head_norms_buf, bs, hook="capture_head_probe")
    if o_f32 is None or norms_buf is None:
        return
    o_f32.copy_(attn_output)
    o_f32.pow_(2)
    torch.sum(o_f32, dim=-1, out=norms_buf)
    norms_buf.sqrt_()

    if is_parallel:
        ones = _rows(attn_module._head_count_ones, bs, fill=1, hook="capture_head_probe")
        if ones is None:
            return
        _scatter_rows(head_norms, attn_module._head_count, slots, norms_buf, ones)
    else:
        mean_buf = attn_module._head_mean_buf
        torch.mean(norms_buf, dim=0, out=mean_buf)
        attn_module._head_count.add_(1)
        mean_buf.sub_(attn_module._head_norms)
        mean_buf.div_(attn_module._head_count)
        attn_module._head_norms.add_(mean_buf)

        max_buf = attn_module._head_max_buf
        torch.amax(norms_buf, dim=0, out=max_buf)
        torch.maximum(attn_module._head_max, max_buf, out=attn_module._head_max)

    if hasattr(attn_module, "_head_stream_buf"):
        n = min(bs, attn_module._head_stream_buf.shape[0])
        attn_module._head_stream_buf[:n].copy_(attn_output[:n])


@torch.no_grad()
def capture_expert_selection(
    gate: nn.Module, topk_ids: torch.Tensor, topk_weights: torch.Tensor,
    req_pool_indices: torch.Tensor | None = None,
) -> None:
    """Expert selection frequency histograms after top-k routing.

    Legacy: freq/wfreq are 1D [num_experts(+shared)].
    Parallel: 2D [max_slots, num_experts(+shared)] via index_put_(accumulate=True).
    """
    if not hasattr(gate, "_capture_expert_sel_freq"):
        return
    if not (_is_real_tensor(topk_ids) and _is_real_tensor(topk_weights)):
        _skip("capture_expert_selection", "not_tensor")
        return

    freq_buf = gate._capture_expert_sel_freq
    is_parallel = freq_buf.dim() == 2
    bs, topk = topk_ids.shape[0], topk_ids.shape[1]
    n = bs * topk
    hook = "capture_expert_selection"

    slots = None
    if is_parallel:
        if req_pool_indices is None:
            _skip(hook, "no_batch")
            return
        slots = _token_slots(req_pool_indices, bs, hook)
        if slots is None:
            return

    expert_flat = _flat(gate._capture_expert_sel_ids_buf, n, hook=hook)
    weight_flat = _flat(gate._capture_expert_sel_weights_buf, n, hook=hook)
    ones_flat = _flat(gate._capture_expert_sel_ones, n, fill=1.0, hook=hook)
    if expert_flat is None or weight_flat is None or ones_flat is None:
        return
    expert_flat.copy_(topk_ids[:bs].reshape(-1))
    weight_flat.copy_(topk_weights[:bs].reshape(-1))

    if is_parallel:
        slot_flat = _flat(gate._capture_expert_sel_slot_flat, n, hook=hook)
        ones_count = _rows(gate._capture_expert_sel_count_ones, bs, fill=1, hook=hook)
        if slot_flat is None or ones_count is None:
            return
        slot_flat.view(bs, topk).copy_(slots.unsqueeze(1).expand(bs, topk))
        freq_buf.index_put_((slot_flat, expert_flat), ones_flat, accumulate=True)
        gate._capture_expert_sel_wfreq.index_put_(
            (slot_flat, expert_flat), weight_flat, accumulate=True,
        )
        gate._capture_expert_sel_count.scatter_add_(0, slots.unsqueeze(1), ones_count)
    else:
        freq_buf.scatter_add_(0, expert_flat, ones_flat)
        gate._capture_expert_sel_wfreq.scatter_add_(0, expert_flat, weight_flat)
        gate._capture_expert_sel_count.add_(bs)


@torch.no_grad()
def capture_expert_selection_from(gate: nn.Module, topk_output, req_pool_indices, *, layer_id=None) -> None:
    """Expert selection from any TopK output type.

    Standard / Packed outputs carry topk_ids directly. A lazy (deferred) output (upstream's BYPASSED format) is
    materialized via to_standard(); types without ids (triton ragged) are skipped and counted.
    """
    if not hasattr(gate, "_capture_expert_sel_freq"):
        return
    ids = getattr(topk_output, "topk_ids", None)
    weights = getattr(topk_output, "topk_weights", None)
    if not (_is_real_tensor(ids) and _is_real_tensor(weights)):
        to_standard = getattr(topk_output, "to_standard", None)
        if to_standard is None:
            _warn_once(("capture_expert_selection", "no_topk_ids"),
                       "capture_expert_selection: %s carries no topk_ids; skipping.", type(topk_output).__name__)
            return
        std = to_standard(layer_id=layer_id)
        ids, weights = std.topk_ids, std.topk_weights
    capture_expert_selection(gate, ids, weights, req_pool_indices)


@torch.no_grad()
def capture_pre_attn(
    layer: nn.Module, hidden_states: torch.Tensor, req_pool_indices: torch.Tensor | None = None
) -> None:
    """Pre-attention hidden state mean (post-input-layernorm, pre-attention). Main stream."""
    if not hasattr(layer, "_capture_pre_attn_accum"):
        return
    if not _is_real_tensor(hidden_states):
        _skip("capture_pre_attn", "not_tensor")
        return
    _capture_hidden_mean(
        layer, hidden_states, req_pool_indices,
        accum_name="_capture_pre_attn_accum", count_name="_capture_pre_attn_count",
        ones_name="_capture_pre_attn_count_ones", scratch_name="_capture_pre_attn_hs_f32",
        mean_name="_capture_pre_attn_mean_buf", hook="capture_pre_attn",
    )


@torch.no_grad()
def capture_pre_moe(
    layer: nn.Module, hidden_states: torch.Tensor, req_pool_indices: torch.Tensor | None = None
) -> None:
    """Pre-MoE hidden state mean (post-MLP-layernorm, pre-MoE dispatch). Main stream."""
    if not hasattr(layer, "_capture_pre_moe_accum"):
        return
    if not _is_real_tensor(hidden_states):
        _skip("capture_pre_moe", "not_tensor")
        return
    _capture_hidden_mean(
        layer, hidden_states, req_pool_indices,
        accum_name="_capture_pre_moe_accum", count_name="_capture_pre_moe_count",
        ones_name="_capture_pre_moe_count_ones", scratch_name="_capture_pre_moe_hs_f32",
        mean_name="_capture_pre_moe_mean_buf", hook="capture_pre_moe",
    )


@torch.no_grad()
def capture_dla(
    layer: nn.Module, hidden_states: torch.Tensor, req_pool_indices: torch.Tensor | None = None
) -> None:
    """capture_logit_attr: Direct Logit Attribution of the most recent token.

    Legacy: last row of the batch (single request).
    Parallel: every row is projected and written (overwrite) into its slot, so
    after a decode step each request's slot holds the attribution of its own
    latest token. Within a multi-token extend chunk the surviving row per slot
    is unspecified, but every decode step overwrites it again.
    """
    if not (hasattr(layer, "_dla_unembed_rows") and hasattr(layer, "_dla_scores")):
        return
    if not _is_real_tensor(hidden_states):
        _skip("capture_dla", "not_tensor")
        return

    scores = layer._dla_scores
    is_parallel = scores.dim() == 2

    if not is_parallel:
        last_f32 = layer._dla_last_f32
        last_f32.copy_(hidden_states[-1])
        torch.mv(layer._dla_unembed_rows, last_f32, out=scores)
        return

    if req_pool_indices is None:
        _skip("capture_dla", "no_batch")
        return
    if not hasattr(layer, "_dla_scratch_rows"):
        _skip("capture_dla", "no_scratch")
        return
    bs = hidden_states.shape[0]
    slots = _token_slots(req_pool_indices, bs, "capture_dla")
    if slots is None:
        return
    hidden_size = layer._dla_unembed_rows.shape[1]
    hs_f32 = _hidden_f32(layer._capture_hs_f32, hidden_states, bs, hidden_size, "capture_dla")
    rows = _rows(layer._dla_scratch_rows, bs, hook="capture_dla")
    if hs_f32 is None or rows is None:
        return
    torch.mm(hs_f32, layer._dla_unembed_rows.t(), out=rows)
    scores.scatter_(0, slots.unsqueeze(1).expand_as(rows), rows)

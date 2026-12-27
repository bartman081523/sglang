"""Buffer Registration — registers capture and intervention buffers on model layers.

Buffers are persistent=False (not saved with model), use fixed GPU addresses
for CUDA graph replay compatibility.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from sglang.srt.capture.config import (
    capture_control_path,
    intervention_control_path,
    CaptureConfigError,
    apply_capture_defaults,
    apply_intervention_defaults,
    infer_enabled,
    resolve_profiles,
    resolve_target_layers,
    validate_capture_config,
    validate_intervention_config,
)
from sglang.srt.capture.intervention_watcher import _normalize_directions_config

logger = logging.getLogger(__name__)

DEFAULT_CONTROL_PATH = Path("/tmp/capture_control.json")
DEFAULT_INTERVENTION_PATH = Path("/tmp/intervention_control.json")

DEFAULT_RESIDUAL_STREAM_LAYERS = [21, 23, 55, 57, 59, 60]


def _attention_tp_size() -> int:
    """Attention-TP size; the gate and the hooks see ``max_bs * attn_tp`` token rows per decode step."""
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().attn_tp_size


def _intervention_scratch_rows(*, cfg_max_batch_size: int, max_req_pool_size: int | None) -> int:
    from sglang.srt.runtime_context import get_parallel

    return max(cfg_max_batch_size, max_req_pool_size or 0) * get_parallel().attn_dp_size


def _intervention_graph_rows(model: nn.Module) -> int:
    """Largest token-row count a captured prefill graph or DSV4 replay-tail graph presents to a hook.

    Reads the resolved prefill bucket list and the tail runner's bound, never defaults, so the
    shared scratch covers every captured shape (BUG-151); 0 when neither kind of graph is captured.
    """
    from sglang.srt.runtime_context import get_exec

    rows = 0
    graph_cfg = get_exec().graph.cuda_graph_config
    if graph_cfg is not None and graph_cfg.prefill.backend not in (None, "disabled"):
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
            get_prefill_num_tokens_to_capture,
        )

        buckets = get_prefill_num_tokens_to_capture(graph_cfg.prefill.bs or [])
        rows = max(buckets, default=0)
    tail = getattr(getattr(model, "model", model), "decoder_replay_tail", None)
    if tail is not None:
        rows = max(rows, tail.runner.max_rows)
    return rows


def _shared_scratch(
    *, rows: int, hidden_size: int, device: torch.device, shared_expert: bool
) -> dict[str, torch.Tensor]:
    """One scratch set aliased into every layer: hooks run one at a time and finish with it on return.

    The shared-expert hook runs on the alt stream concurrently with routed experts, so it gets
    its own tensors; its output buffer stays live until that layer's shared experts read it.
    One set serves all layers because each dual-stream layer joins the alt stream before the MoE
    combine (main ``wait_stream(alt)`` in forward_normal_dual_stream), so layer L's reads finish first.
    """
    from sglang.srt.capture.intervention import MAX_DIRS

    f32 = dict(dtype=torch.float32, device=device)
    bufs = {
        "_residual_hs_f32": torch.zeros(rows, hidden_size, **f32),
        "_residual_projs": torch.zeros(rows, MAX_DIRS, **f32),
        "_residual_correction": torch.zeros(rows, hidden_size, **f32),
        "_pre_attn_proj": torch.zeros(rows, **f32),
    }
    if shared_expert:
        bufs["_shared_expert_hs_f32"] = torch.zeros(rows, hidden_size, **f32)
        bufs["_shared_expert_proj"] = torch.zeros(rows, **f32)
        bufs["_shared_expert_out"] = torch.zeros(
            rows, hidden_size, dtype=torch.bfloat16, device=device
        )
    return bufs


def register_capture_buffers(
    model: nn.Module,
    control_path: Path | None = None,
    max_running_requests: int | None = None,
    max_prefill_tokens: int | None = None,
) -> dict[str, Any] | None:
    """Register all capture buffers on model layers.

    Registers: capture_gate_logits, capture_layer_output, capture_mla_latent,
    capture_head_norms, capture_logit_attr, capture_pre_moe, capture_pre_attn,
    capture_expert_selection.
    Reads config from control_path. Returns the config dict if enabled, None otherwise.
    """
    if control_path is None:
        control_path = capture_control_path()
    if control_path.exists():
        cfg = json.loads(control_path.read_text())
    else:
        cfg = {"enabled": False}

    cfg = apply_capture_defaults(cfg)

    if not cfg.get("enabled", False):
        return None

    validate_capture_config(cfg)

    model_inner = getattr(model, "model", model)
    layers = list(model_inner.layers)
    config = getattr(model, "config", getattr(model_inner, "config", None))

    hidden_size = getattr(config, "hidden_size", 4096)
    n_experts = getattr(config, "n_routed_experts", getattr(config, "num_experts", 256))
    n_shared = getattr(config, "n_shared_experts", 0) or 0
    # topk_ids may include fused shared expert indices (e.g. index 256 for E=257)
    n_experts_sel = n_experts + n_shared
    kv_rank = getattr(config, "kv_lora_rank", 0)
    topk = getattr(config, "num_experts_per_tok", 6)
    residual_layers = set(cfg.get("residual_stream_layers", cfg.get("e2_stream_layers", DEFAULT_RESIDUAL_STREAM_LAYERS)))
    head_probe_layers = set(cfg.get("head_probe_layers", cfg.get("e4_head_probe_layers", [])))
    head_stream_layers = set(cfg.get("head_stream_layers", cfg.get("e4_stream_layers", [])))
    dla_targets = cfg.get("dla_target_tokens", cfg.get("e5_target_tokens", []))
    max_prefill = cfg.get("max_prefill_tokens", 8192)
    parallel_capture = cfg.get("parallel_capture", False)
    cfg_max_slots = cfg.get("max_slots", 256)
    if parallel_capture and max_running_requests is not None:
        max_slots = max(max_running_requests, cfg_max_slots)
        if max_slots > cfg_max_slots:
            logger.info(
                "[capture] max_slots raised from %d to %d (pool_alloc_size=%d)",
                cfg_max_slots, max_slots, max_running_requests,
            )
    else:
        max_slots = cfg_max_slots

    max_bs = cfg.get("max_batch_size", 256)
    attn_tp_size = _attention_tp_size()
    # Scratch rows are sized for decode graphs only; larger eager prefill chunks
    # use allocating fallbacks in cuda_graph_capture (sizing to chunked_prefill OOMs).
    max_tokens = max_bs * attn_tp_size
    if max_prefill_tokens is not None and max_prefill_tokens > max_tokens:
        logger.info(
            "[capture] scratch rows=%d < chunked_prefill=%d: larger extend chunks use eager fallback",
            max_tokens, max_prefill_tokens,
        )

    for i, layer in enumerate(layers):
        dev = next(layer.parameters()).device

        # capture_gate_logits: routing mean + max + top-k frequency (on gate module)
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is not None and cfg.get("capture_routing", True):
            if parallel_capture:
                gate.register_buffer(
                    "_routing_accum",
                    torch.zeros(max_slots, n_experts, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_routing_count",
                    torch.zeros(max_slots, 1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_routing_topk_accum",
                    torch.zeros(max_slots, n_experts, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_routing_max",
                    torch.full((max_slots, n_experts), float("-inf"), dtype=torch.float32, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_routing_count_ones",
                    torch.ones(max_tokens, 1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
            else:
                gate.register_buffer(
                    "_routing_accum",
                    torch.zeros(n_experts, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_routing_count",
                    torch.zeros(1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_routing_prefill_count",
                    torch.zeros(1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_routing_topk_accum",
                    torch.zeros(n_experts, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_routing_max",
                    torch.full((n_experts,), float("-inf"), dtype=torch.float32, device=dev),
                    persistent=False,
                )
            gate._routing_topk_k = topk

            # capture_gate_logits scratch buffers (pre-allocated for CUDA graph safety)
            # Gate sees gathered tokens: max_tokens = max_bs * attention_tp_size
            gate.register_buffer(
                "_routing_logits_f32",
                torch.zeros(max_tokens, n_experts, dtype=torch.float32, device=dev),
                persistent=False,
            )
            gate.register_buffer(
                "_routing_mean_buf",
                torch.zeros(n_experts, dtype=torch.float32, device=dev),
                persistent=False,
            )
            gate.register_buffer(
                "_routing_max_buf",
                torch.zeros(n_experts, dtype=torch.float32, device=dev),
                persistent=False,
            )
            gate.register_buffer(
                "_routing_topk_vals",
                torch.zeros(max_tokens, topk, dtype=torch.float32, device=dev),
                persistent=False,
            )
            gate.register_buffer(
                "_routing_topk_indices",
                torch.zeros(max_tokens, topk, dtype=torch.int64, device=dev),
                persistent=False,
            )
            gate.register_buffer(
                "_routing_ones_buf",
                torch.ones(max_tokens * topk, dtype=torch.float32, device=dev),
                persistent=False,
            )
            gate.register_buffer(
                "_routing_slot_flat",
                torch.zeros(max_tokens * topk, dtype=torch.int64, device=dev),
                persistent=False,
            )
            gate.register_buffer(
                "_routing_iter_max_val",
                torch.zeros(max_tokens, dtype=torch.float32, device=dev),
                persistent=False,
            )
            gate.register_buffer(
                "_routing_iter_max_idx",
                torch.zeros(max_tokens, dtype=torch.int64, device=dev),
                persistent=False,
            )

        # capture_expert_selection: per-expert frequency histograms
        if gate is not None and cfg.get("capture_expert_selection", False):
            if parallel_capture:
                gate.register_buffer(
                    "_capture_expert_sel_freq",
                    torch.zeros(max_slots, n_experts_sel, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_capture_expert_sel_wfreq",
                    torch.zeros(max_slots, n_experts_sel, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_capture_expert_sel_count",
                    torch.zeros(max_slots, 1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_capture_expert_sel_count_ones",
                    torch.ones(max_tokens, 1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_capture_expert_sel_ones",
                    torch.ones(max_tokens * topk, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_capture_expert_sel_slot_flat",
                    torch.zeros(max_tokens * topk, dtype=torch.int64, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_capture_expert_sel_ids_buf",
                    torch.zeros(max_tokens * topk, dtype=torch.int64, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_capture_expert_sel_weights_buf",
                    torch.zeros(max_tokens * topk, dtype=torch.float32, device=dev),
                    persistent=False,
                )
            else:
                gate.register_buffer(
                    "_capture_expert_sel_freq",
                    torch.zeros(n_experts_sel, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_capture_expert_sel_wfreq",
                    torch.zeros(n_experts_sel, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_capture_expert_sel_count",
                    torch.zeros(1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_capture_expert_sel_ones",
                    torch.ones(max_tokens * topk, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_capture_expert_sel_ids_buf",
                    torch.zeros(max_tokens * topk, dtype=torch.int64, device=dev),
                    persistent=False,
                )
                gate.register_buffer(
                    "_capture_expert_sel_weights_buf",
                    torch.zeros(max_tokens * topk, dtype=torch.float32, device=dev),
                    persistent=False,
                )

        # capture_layer_output: residual mean (all layers)
        if cfg.get("capture_residual", True):
            if parallel_capture:
                layer.register_buffer(
                    "_residual_accum",
                    torch.zeros(max_slots, hidden_size, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                layer.register_buffer(
                    "_residual_count",
                    torch.zeros(max_slots, 1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
                layer.register_buffer(
                    "_residual_count_ones",
                    torch.ones(max_tokens, 1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
            else:
                layer.register_buffer(
                    "_residual_accum",
                    torch.zeros(hidden_size, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                layer.register_buffer(
                    "_residual_count",
                    torch.zeros(1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
            # capture_layer_output scratch buffers (hidden_states has gathered token count)
            layer.register_buffer(
                "_capture_hs_f32",
                torch.zeros(max_tokens, hidden_size, dtype=torch.float32, device=dev),
                persistent=False,
            )
            layer.register_buffer(
                "_residual_mean_buf",
                torch.zeros(hidden_size, dtype=torch.float32, device=dev),
                persistent=False,
            )

            # Per-token stream is single-request only and never flushed in parallel mode.
            if i in residual_layers and not parallel_capture:
                layer.register_buffer(
                    "_residual_stream_buf",
                    torch.zeros(max_prefill, hidden_size, dtype=torch.bfloat16, device=dev),
                    persistent=False,
                )

        # capture_mla_latent: MLA latent snapshot + deferred accumulation.
        # _mla_snapshot: single copy_() on stream_kv (respects single-write constraint).
        # _mla_accum: accumulation happens on main stream via accumulate_mla_snapshot().
        attn = getattr(layer, "self_attn", getattr(layer, "attn", None))
        if attn is not None and kv_rank > 0 and cfg.get("capture_mla_latent", True):
            # Legacy: first token row only. Parallel: one row per token, [max_tokens, kv_rank].
            attn.register_buffer(
                "_mla_snapshot",
                torch.zeros(
                    (max_tokens, kv_rank) if parallel_capture else (kv_rank,),
                    dtype=torch.float32,
                    device=dev,
                ),
                persistent=False,
            )
            attn._mla_snapshot_rows = 0
            attn._mla_snapshot_big = None
            if parallel_capture:
                attn.register_buffer(
                    "_mla_accum",
                    torch.zeros(max_slots, kv_rank, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                attn.register_buffer(
                    "_mla_count",
                    torch.zeros(max_slots, 1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
                attn.register_buffer(
                    "_mla_count_ones",
                    torch.ones(max_tokens, 1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
                attn.register_buffer(
                    "_mla_val_scratch",
                    torch.zeros(1, kv_rank, dtype=torch.float32, device=dev),
                    persistent=False,
                )
            else:
                attn.register_buffer(
                    "_mla_accum",
                    torch.zeros(kv_rank, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                attn.register_buffer(
                    "_mla_count",
                    torch.zeros(1, dtype=torch.int64, device=dev),
                    persistent=False,
                )

        # capture_head_norms: Per-head attention probe (on attention module)
        if i in head_probe_layers and attn is not None:
            n_heads_local = getattr(config, "num_attention_heads", 128) // attn_tp_size
            head_dim = getattr(config, "head_dim", 192)

            if parallel_capture:
                attn.register_buffer(
                    "_head_norms",
                    torch.zeros(max_slots, n_heads_local, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                attn.register_buffer(
                    "_head_count",
                    torch.zeros(max_slots, 1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
                attn.register_buffer(
                    "_head_count_ones",
                    torch.ones(max_tokens, 1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
            else:
                attn.register_buffer(
                    "_head_norms",
                    torch.zeros(n_heads_local, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                attn.register_buffer(
                    "_head_count",
                    torch.zeros(1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
            attn.register_buffer(
                "_head_max",
                torch.zeros(n_heads_local, dtype=torch.float32, device=dev),
                persistent=False,
            )
            attn.register_buffer(
                "_head_o_f32",
                torch.zeros(max_tokens, n_heads_local, head_dim, dtype=torch.float32, device=dev),
                persistent=False,
            )
            attn.register_buffer(
                "_head_norms_buf",
                torch.zeros(max_tokens, n_heads_local, dtype=torch.float32, device=dev),
                persistent=False,
            )
            attn.register_buffer(
                "_head_mean_buf",
                torch.zeros(n_heads_local, dtype=torch.float32, device=dev),
                persistent=False,
            )
            attn.register_buffer(
                "_head_max_buf",
                torch.zeros(n_heads_local, dtype=torch.float32, device=dev),
                persistent=False,
            )

            if i in head_stream_layers:
                attn.register_buffer(
                    "_head_stream_buf",
                    torch.zeros(max_prefill, n_heads_local, head_dim, dtype=torch.bfloat16, device=dev),
                    persistent=False,
                )

        # capture_pre_moe: hidden state mean at post-MLP-layernorm, pre-MoE dispatch
        if cfg.get("capture_pre_moe", False):
            if parallel_capture:
                layer.register_buffer(
                    "_capture_pre_moe_accum",
                    torch.zeros(max_slots, hidden_size, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                layer.register_buffer(
                    "_capture_pre_moe_count",
                    torch.zeros(max_slots, 1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
                layer.register_buffer(
                    "_capture_pre_moe_count_ones",
                    torch.ones(max_tokens, 1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
            else:
                layer.register_buffer(
                    "_capture_pre_moe_accum",
                    torch.zeros(hidden_size, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                layer.register_buffer(
                    "_capture_pre_moe_count",
                    torch.zeros(1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
            layer.register_buffer(
                "_capture_pre_moe_hs_f32",
                torch.zeros(max_tokens, hidden_size, dtype=torch.float32, device=dev),
                persistent=False,
            )
            layer.register_buffer(
                "_capture_pre_moe_mean_buf",
                torch.zeros(hidden_size, dtype=torch.float32, device=dev),
                persistent=False,
            )

        # capture_pre_attn: hidden state mean at post-attention-layernorm, pre-MLA
        if cfg.get("capture_pre_attn", False):
            if parallel_capture:
                layer.register_buffer(
                    "_capture_pre_attn_accum",
                    torch.zeros(max_slots, hidden_size, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                layer.register_buffer(
                    "_capture_pre_attn_count",
                    torch.zeros(max_slots, 1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
                layer.register_buffer(
                    "_capture_pre_attn_count_ones",
                    torch.ones(max_tokens, 1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
            else:
                layer.register_buffer(
                    "_capture_pre_attn_accum",
                    torch.zeros(hidden_size, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                layer.register_buffer(
                    "_capture_pre_attn_count",
                    torch.zeros(1, dtype=torch.int64, device=dev),
                    persistent=False,
                )
            layer.register_buffer(
                "_capture_pre_attn_hs_f32",
                torch.zeros(max_tokens, hidden_size, dtype=torch.float32, device=dev),
                persistent=False,
            )
            layer.register_buffer(
                "_capture_pre_attn_mean_buf",
                torch.zeros(hidden_size, dtype=torch.float32, device=dev),
                persistent=False,
            )

        # capture_logit_attr: DLA scores (on decoder layer)
        if dla_targets:
            unembed = model_inner.embed_tokens.weight[dla_targets]
            layer.register_buffer(
                "_dla_unembed_rows", unembed.float().to(dev), persistent=False
            )
            if parallel_capture:
                layer.register_buffer(
                    "_dla_scores",
                    torch.zeros(max_slots, len(dla_targets), dtype=torch.float32, device=dev),
                    persistent=False,
                )
            else:
                layer.register_buffer(
                    "_dla_scores",
                    torch.zeros(len(dla_targets), dtype=torch.float32, device=dev),
                    persistent=False,
                )
            # capture_logit_attr scratch buffers
            layer.register_buffer(
                "_dla_last_f32",
                torch.zeros(hidden_size, dtype=torch.float32, device=dev),
                persistent=False,
            )
            if parallel_capture:
                layer.register_buffer(
                    "_dla_scratch_scores",
                    torch.zeros(len(dla_targets), dtype=torch.float32, device=dev),
                    persistent=False,
                )
                layer.register_buffer(
                    "_dla_scratch_rows",
                    torch.zeros(max_tokens, len(dla_targets), dtype=torch.float32, device=dev),
                    persistent=False,
                )

    logger.info(
        "[capture] Registered buffers: %d layers, %d experts, routing=%s, residual=%s, mla=%s, "
        "residual_stream=%s, head_probe=%s, parallel=%s (max_slots=%d)",
        len(layers),
        n_experts,
        cfg.get("capture_routing", True),
        cfg.get("capture_residual", True),
        cfg.get("capture_mla_latent", True),
        sorted(residual_layers),
        sorted(head_probe_layers),
        parallel_capture,
        max_slots,
    )

    # DEBUG: log data_ptr and size of every capture buffer for overlap analysis
    _log_capture_buffer_addresses(model_inner, layers)

    return cfg


def _log_capture_buffer_addresses(model_inner: nn.Module, layers: list) -> None:
    """Temporary debug logging: print data_ptr + nbytes for all capture buffers."""
    total_bytes = 0
    for i, layer in enumerate(layers):
        for owner_name, owner in [("layer", layer)]:
            for name, buf in owner.named_buffers(prefix="", recurse=False):
                if name.startswith("_"):
                    addr = buf.data_ptr()
                    nbytes = buf.nelement() * buf.element_size()
                    total_bytes += nbytes
                    logger.info(
                        "[capture-debug] L%02d %-35s ptr=0x%016x  end=0x%016x  size=%d bytes  shape=%s  dtype=%s",
                        i, name, addr, addr + nbytes, nbytes, list(buf.shape), buf.dtype,
                    )

        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is not None:
            for name, buf in gate.named_buffers(prefix="", recurse=False):
                if name.startswith("_"):
                    addr = buf.data_ptr()
                    nbytes = buf.nelement() * buf.element_size()
                    total_bytes += nbytes
                    logger.info(
                        "[capture-debug] L%02d gate.%-30s ptr=0x%016x  end=0x%016x  size=%d bytes  shape=%s  dtype=%s",
                        i, name, addr, addr + nbytes, nbytes, list(buf.shape), buf.dtype,
                    )

        attn = getattr(layer, "self_attn", getattr(layer, "attn", None))
        if attn is not None:
            for name, buf in attn.named_buffers(prefix="", recurse=False):
                if name.startswith("_"):
                    addr = buf.data_ptr()
                    nbytes = buf.nelement() * buf.element_size()
                    total_bytes += nbytes
                    logger.info(
                        "[capture-debug] L%02d attn.%-30s ptr=0x%016x  end=0x%016x  size=%d bytes  shape=%s  dtype=%s",
                        i, name, addr, addr + nbytes, nbytes, list(buf.shape), buf.dtype,
                    )

    logger.info("[capture-debug] Total capture buffer memory: %.2f MiB", total_bytes / (1024 * 1024))


def decoder_replay_tail_active(model: nn.Module) -> bool:
    """True when the model built a DeepSeek-V4 DecoderReplayTail (row-bucket graphs of its late layers)."""
    # Only DeepseekV4Model defines decoder_replay_tail (class default None); other architectures lack it.
    return getattr(getattr(model, "model", model), "decoder_replay_tail", None) is not None


def register_intervention_buffers(
    model: nn.Module,
    control_path: Path | None = None,
    max_req_pool_size: int | None = None,
) -> dict[str, Any] | None:
    """Register intervention buffers on gate and layer modules.

    Registers on ALL layers with no-op defaults. Config controls which layers
    get active values loaded. Multi-direction: gate offset and residual use
    [max_dirs, dim] buffers with [max_dirs] alpha vectors.
    """
    from sglang.srt.capture.intervention import MAX_DIRS

    if control_path is None:
        control_path = intervention_control_path()
    if control_path.exists():
        cfg = json.loads(control_path.read_text())
    else:
        cfg = {"enabled": False}

    if "enabled" not in cfg:
        cfg["enabled"] = infer_enabled(cfg)

    cfg = apply_intervention_defaults(cfg)

    if not cfg["enabled"]:
        return None

    validate_intervention_config(cfg)

    profiles = resolve_profiles(cfg)
    n_profiles = len(profiles)
    profile_names = list(profiles.keys())

    for pname, pcfg in profiles.items():
        try:
            validate_intervention_config(pcfg)
        except CaptureConfigError as e:
            raise CaptureConfigError(f"Profile '{pname}': {e}") from e

    model_inner = getattr(model, "model", model)
    layers = list(model_inner.layers)
    config = getattr(model, "config", getattr(model_inner, "config", None))
    n_experts = getattr(config, "n_routed_experts", getattr(config, "num_experts", 256))
    hidden_size = getattr(config, "hidden_size", 4096)

    # Scratch covers every decode-graph shape (graph batch <= req pool size; DP attention gathers
    # attn_dp ranks' rows) and every captured prefill / replay-tail bucket; larger eager forwards
    # use the allocating fallback (BUG-151).
    decode_rows = _intervention_scratch_rows(
        cfg_max_batch_size=cfg.get("max_batch_size", 256),
        max_req_pool_size=max_req_pool_size,
    )
    graph_rows = _intervention_graph_rows(model)
    max_tokens_interv = max(decode_rows, graph_rows)
    logger.info(
        "[intervention] shared scratch rows=%d (decode %d, prefill/tail graphs %d; larger eager "
        "forwards: allocating fallback)",
        max_tokens_interv, decode_rows, graph_rows,
    )
    first_param = next(model.parameters())
    # Only unfused shared experts run the hook; fused ones (e.g. GLM-5.3) keep shared_experts=None.
    any_unfused_shared_experts = any(
        getattr(getattr(layer, "mlp", None), "shared_experts", None) is not None for layer in layers
    )
    shared = _shared_scratch(
        rows=max_tokens_interv,
        hidden_size=hidden_size,
        device=first_param.device,
        shared_expert=any_unfused_shared_experts,
    )

    for layer in layers:
        # shared_expert buffers default to None for intervention.py None checks
        moe = getattr(layer, "mlp", None)
        if moe is not None and not hasattr(moe, "_shared_expert_hs_f32"):
            moe.register_buffer("_shared_expert_hs_f32", None, persistent=False)
        # pre_attn buffer default for None checks
        if not hasattr(layer, "_residual_hs_f32"):
            layer.register_buffer("_residual_hs_f32", None, persistent=False)

    registered_count = 0
    for i, layer in enumerate(layers):
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is None:
            continue

        dev = next(gate.parameters()).device

        # intervention_gate_offset: multi-direction gate offset, profiled
        gate.register_buffer(
            "_gate_offset_dirs_p",
            torch.zeros(n_profiles, MAX_DIRS, n_experts, dtype=torch.float32, device=dev),
            persistent=False,
        )
        gate.register_buffer(
            "_gate_offset_alphas_p",
            torch.zeros(n_profiles, MAX_DIRS, dtype=torch.float32, device=dev),
            persistent=False,
        )
        gate.register_buffer(
            "_gate_offset_composite_p",
            torch.zeros(n_profiles, n_experts, dtype=torch.float32, device=dev),
            persistent=False,
        )
        # Backward compat: profile[0] views under old names
        gate._gate_offset_dirs = gate._gate_offset_dirs_p[0]
        gate._gate_offset_alphas = gate._gate_offset_alphas_p[0]
        gate._gate_offset_composite = gate._gate_offset_composite_p[0]

        # intervention_logit_floor, profiled
        gate.register_buffer(
            "_logit_floor_p",
            torch.full(
                (n_profiles, n_experts), float("-inf"), dtype=torch.float32, device=dev
            ),
            persistent=False,
        )
        gate._logit_floor = gate._logit_floor_p[0]

        # intervention_pre_moe: multi-direction residual subtraction, profiled
        layer.register_buffer(
            "_residual_dirs_p",
            torch.zeros(n_profiles, MAX_DIRS, hidden_size, dtype=torch.float32, device=dev),
            persistent=False,
        )
        layer.register_buffer(
            "_residual_alphas_p",
            torch.zeros(n_profiles, MAX_DIRS, dtype=torch.float32, device=dev),
            persistent=False,
        )
        # Backward compat
        layer._residual_dirs = layer._residual_dirs_p[0]
        layer._residual_alphas = layer._residual_alphas_p[0]
        # intervention_pre_moe scratch: aliases of the shared set (residual hooks see gathered tokens)
        for name in ("_residual_hs_f32", "_residual_projs", "_residual_correction"):
            layer.register_buffer(name, shared[name], persistent=False)

        # intervention_post_layer: multi-direction post-layer subtraction, profiled
        layer.register_buffer(
            "_post_layer_dirs_p",
            torch.zeros(n_profiles, MAX_DIRS, hidden_size, dtype=torch.float32, device=dev),
            persistent=False,
        )
        layer.register_buffer(
            "_post_layer_alphas_p",
            torch.zeros(n_profiles, MAX_DIRS, dtype=torch.float32, device=dev),
            persistent=False,
        )
        layer._post_layer_dirs = layer._post_layer_dirs_p[0]
        layer._post_layer_alphas = layer._post_layer_alphas_p[0]

        # intervention_shared_expert: direction subtraction, profiled
        moe = getattr(layer, "mlp", None)
        has_shared_experts = moe is not None and hasattr(moe, "shared_experts")
        if has_shared_experts and cfg.get("shared_expert_intervention", False):
            moe.register_buffer(
                "_shared_expert_direction_p",
                torch.zeros(n_profiles, hidden_size, dtype=torch.float32, device=dev),
                persistent=False,
            )
            moe.register_buffer(
                "_shared_expert_alpha_p",
                torch.zeros(n_profiles, dtype=torch.float32, device=dev),
                persistent=False,
            )
            moe._shared_expert_direction = moe._shared_expert_direction_p[0]
            moe._shared_expert_alpha = moe._shared_expert_alpha_p[0:1]
            # Scratch: aliases of the shared shared-expert set (shared across profiles and layers);
            # stays None when no layer runs the hook, which then returns early.
            if "_shared_expert_hs_f32" in shared:
                for name in ("_shared_expert_hs_f32", "_shared_expert_proj", "_shared_expert_out"):
                    moe.register_buffer(name, shared[name], persistent=False)

        registered_count += 1

    # intervention_pre_attn: register on ALL layers (not gated by MoE gate presence).
    # Pre-attn fires at post-attention-layernorm, before MLA — unrelated to MoE.
    # Always register if any profile has a pre_attn_intervention section (even disabled),
    # so buffers are ready for hot-reload by the watcher.
    pre_attn_count = 0
    any_profile_has_pre_attn = any(
        bool(p.get("pre_attn_intervention"))
        for p in profiles.values()
    )
    if any_profile_has_pre_attn:
        for i, layer in enumerate(layers):
            dev = next(layer.parameters()).device
            layer.register_buffer(
                "_pre_attn_direction_p",
                torch.zeros(n_profiles, hidden_size, dtype=torch.float32, device=dev),
                persistent=False,
            )
            layer.register_buffer(
                "_pre_attn_alpha_p",
                torch.zeros(n_profiles, dtype=torch.float32, device=dev),
                persistent=False,
            )
            # Backward compat views into profile[0]
            layer._pre_attn_direction = layer._pre_attn_direction_p[0]
            layer._pre_attn_alpha = layer._pre_attn_alpha_p[0:1]
            # Scratch: aliases of the shared set (shared across profiles and layers)
            layer.register_buffer("_pre_attn_proj", shared["_pre_attn_proj"], persistent=False)
            if layer._residual_hs_f32 is None:
                layer.register_buffer(
                    "_residual_hs_f32", shared["_residual_hs_f32"], persistent=False
                )

            pre_attn_count += 1

    pre_attn_rank = _register_pre_attn_multi(
        layers, cfg=cfg, profiles=profiles, n_profiles=n_profiles,
        hidden_size=hidden_size, rows=max_tokens_interv, any_pre_attn=any_profile_has_pre_attn,
    )

    from sglang.srt.capture.intervention import GciState, set_gci_state

    set_gci_state(
        GciState(
            device=first_param.device,
            hidden_size=hidden_size,
            n_profiles=n_profiles,
            n_experts=n_experts,
        )
    )

    # Store profile mapping on model for watcher and Phase 2 dispatch
    model_inner._intervention_profile_map = {
        name: idx for idx, name in enumerate(profile_names)
    }
    model_inner._intervention_n_profiles = n_profiles

    # Load precomputed values per profile
    for profile_idx, profile_name in enumerate(profile_names):
        profile_cfg = profiles[profile_name]
        _load_intervention_artifacts(
            model_inner, layers, profile_cfg, profile_idx=profile_idx,
        )

    logger.info(
        "[intervention] Registered buffers on %d/%d layers (gate), %d/%d layers (pre_attn), "
        "%d profile(s): %s",
        registered_count,
        len(layers),
        pre_attn_count,
        len(layers),
        n_profiles,
        profile_names,
    )
    if pre_attn_rank > 1:
        logger.info("[intervention] pre_attn max_directions %d (rank-k path on %d/%d layers)",
                    pre_attn_rank, pre_attn_count, len(layers))

    return cfg


def _register_pre_attn_multi(layers, *, cfg, profiles, n_profiles, hidden_size, rows, any_pre_attn) -> int:
    """Rank-k pre_attn buffers when the startup max_directions > 1; returns the rank (1 = legacy path only).

    The rank is a Python int on each layer, fixed here for the server's lifetime: a CUDA graph captured
    with one path can never be replayed after a reload asks for the other.
    """
    if not any(isinstance(c.get("pre_attn_intervention"), dict) and "max_directions" in c["pre_attn_intervention"]
               for c in [cfg, *profiles.values()]):
        return 1  # the default, without importing the rank-k module (legacy startups are untouched)
    from sglang.srt.capture import pre_attn_multi

    k = pre_attn_multi.max_directions_of(cfg, profiles)
    if k == 1 or not any_pre_attn:
        return 1
    for layer in layers:
        dev = next(layer.parameters()).device
        layer.register_buffer(
            "_pre_attn_dirs_p", torch.zeros(n_profiles, k, hidden_size, dtype=torch.float32, device=dev),
            persistent=False,
        )
        layer.register_buffer(
            "_pre_attn_alphas_p", torch.zeros(n_profiles, k, dtype=torch.float32, device=dev), persistent=False,
        )
        layer.register_buffer("_pre_attn_projs", torch.zeros(rows, k, dtype=torch.float32, device=dev),
                              persistent=False)
        layer._pre_attn_rank = k
    return k


def _load_intervention_artifacts(
    model_inner: nn.Module,
    layers: list,
    cfg: dict[str, Any],
    *,
    profile_idx: int = 0,
) -> None:
    """Load precomputed intervention tensors into profile-indexed buffer slices.

    Each section resolves its own target layers via resolve_target_layers,
    allowing sections with different alpha_per_layer coverage to target
    different layer sets when top-level 'layers' is absent.
    """
    from sglang.srt.capture.intervention import MAX_DIRS

    gate_offset_cfg = cfg.get("gate_offset", {})
    logit_floor_cfg = cfg.get("logit_floor", {})
    residual_cfg = cfg.get("residual_direction", {})
    p = profile_idx

    # intervention_gate_offset: load multi-direction gate offsets
    if gate_offset_cfg.get("enabled", True):
        target_layers = resolve_target_layers(cfg, section_key="gate_offset", warn=True)
        dir_entries = _normalize_directions_config(gate_offset_cfg)
        for slot_idx, entry in enumerate(dir_entries[:MAX_DIRS]):
            path = entry.get("path", "")
            global_alpha = float(entry.get("alpha", 0.0))
            per_layer_alphas = entry.get("alpha_per_layer", {})
            label = entry.get("label", f"slot_{slot_idx}")
            if not path or not Path(path).exists():
                continue
            directions = torch.load(path, weights_only=True, map_location="cpu")
            for i in target_layers:
                if i >= len(layers):
                    continue
                gate = getattr(getattr(layers[i], "mlp", None), "gate", None)
                if gate is None or not hasattr(gate, "_gate_offset_dirs_p"):
                    continue
                key = f"layer_{i}" if f"layer_{i}" in directions else str(i)
                if key in directions:
                    gate._gate_offset_dirs_p[p][slot_idx].copy_(
                        directions[key].float().to(gate._gate_offset_dirs_p.device)
                    )
                    alpha = float(per_layer_alphas.get(str(i), global_alpha))
                    gate._gate_offset_alphas_p[p][slot_idx] = alpha
            alpha_desc = f"per-layer ({len(per_layer_alphas)} layers)" if per_layer_alphas else f"{global_alpha:.2f}"
            logger.info(
                "[intervention] [profile %d] Loaded gate offset slot %d (%s) from %s (alpha=%s)",
                p, slot_idx, label, path, alpha_desc,
            )

        # Pre-compute composite for each target layer
        for i in target_layers:
            if i >= len(layers):
                continue
            gate = getattr(getattr(layers[i], "mlp", None), "gate", None)
            if gate is None or not hasattr(gate, "_gate_offset_composite_p"):
                continue
            composite = gate._gate_offset_alphas_p[p] @ gate._gate_offset_dirs_p[p]
            gate._gate_offset_composite_p[p].copy_(composite)

    # intervention_logit_floor: load floor values (per-layer [n_experts] tensors)
    if logit_floor_cfg.get("enabled", False):
        target_layers = resolve_target_layers(cfg, section_key="logit_floor", warn=True)
        floor_path = logit_floor_cfg.get("floor_values_path")
        if floor_path and Path(floor_path).exists():
            floors = torch.load(floor_path, weights_only=True, map_location="cpu")
            for i in target_layers:
                if i >= len(layers):
                    continue
                gate = getattr(getattr(layers[i], "mlp", None), "gate", None)
                if gate is None or not hasattr(gate, "_logit_floor_p"):
                    continue
                key = f"layer_{i}" if f"layer_{i}" in floors else str(i)
                if key in floors:
                    gate._logit_floor_p[p].copy_(
                        floors[key].float().to(gate._logit_floor_p.device)
                    )
            logger.info(
                "[intervention] [profile %d] Loaded logit floor from %s", p, floor_path,
            )

    # intervention_pre_moe: load multi-direction residual directions
    if residual_cfg.get("enabled", False):
        target_layers = resolve_target_layers(cfg, section_key="residual_direction", warn=True)
        dir_entries = _normalize_directions_config(residual_cfg)
        for slot_idx, entry in enumerate(dir_entries[:MAX_DIRS]):
            path = entry.get("path", "")
            global_alpha = float(entry.get("alpha", 0.0))
            per_layer_alphas = entry.get("alpha_per_layer", {})
            label = entry.get("label", f"slot_{slot_idx}")
            if not path or not Path(path).exists():
                continue
            directions = torch.load(path, weights_only=True, map_location="cpu")
            stacked = None
            if isinstance(directions, dict) and "direction" in directions:
                v = directions["direction"]
                if isinstance(v, torch.Tensor) and v.dim() == 2:
                    stacked = v
            for i in target_layers:
                if i >= len(layers):
                    continue
                layer = layers[i]
                if not hasattr(layer, "_residual_dirs_p"):
                    continue
                d = None
                if stacked is not None and i < stacked.shape[0]:
                    d = stacked[i].float()
                else:
                    key = f"layer_{i}" if f"layer_{i}" in directions else str(i)
                    if key in directions:
                        d = directions[key].float()
                if d is not None:
                    d = d / (d.norm() + 1e-8)
                    layer._residual_dirs_p[p][slot_idx].copy_(
                        d.to(layer._residual_dirs_p.device)
                    )
                    alpha = float(per_layer_alphas.get(str(i), global_alpha))
                    layer._residual_alphas_p[p][slot_idx] = alpha
            alpha_desc = f"per-layer ({len(per_layer_alphas)} layers)" if per_layer_alphas else f"{global_alpha:.2f}"
            logger.info(
                "[intervention] [profile %d] Loaded residual dir slot %d (%s) from %s (alpha=%s)",
                p, slot_idx, label, path, alpha_desc,
            )

    # intervention_shared_expert: load direction
    shared_expert_cfg = cfg.get("shared_expert_intervention", {})
    if isinstance(shared_expert_cfg, dict) and shared_expert_cfg.get("enabled", False):
        target_layers = resolve_target_layers(cfg, section_key="shared_expert_intervention", warn=True)
        se_path = shared_expert_cfg.get("direction_path", "")
        se_alpha_raw = shared_expert_cfg.get("alpha", 0.0)
        se_alpha = 0.0 if isinstance(se_alpha_raw, str) else float(se_alpha_raw)
        se_per_layer = shared_expert_cfg.get("alpha_per_layer", {})
        if se_path and Path(se_path).exists():
            directions = torch.load(se_path, weights_only=True, map_location="cpu")
            for i in target_layers:
                if i >= len(layers):
                    continue
                moe = getattr(layers[i], "mlp", None)
                if moe is None or not hasattr(moe, "_shared_expert_direction_p"):
                    continue
                key = f"layer_{i}" if f"layer_{i}" in directions else str(i)
                if key in directions:
                    d = directions[key].float()
                    d = d / (d.norm() + 1e-8)
                    moe._shared_expert_direction_p[p].copy_(
                        d.to(moe._shared_expert_direction_p.device)
                    )
                    alpha = float(se_per_layer.get(str(i), se_alpha))
                    moe._shared_expert_alpha_p[p] = alpha
            alpha_desc = f"per-layer ({len(se_per_layer)} layers)" if se_per_layer else f"{se_alpha:.2f}"
            logger.info(
                "[intervention] [profile %d] Loaded shared expert direction from %s (alpha=%s)",
                p, se_path, alpha_desc,
            )

    # intervention_post_layer: load multi-direction post-layer directions
    post_layer_cfg = cfg.get("post_layer_intervention", {})
    if isinstance(post_layer_cfg, dict) and post_layer_cfg.get("enabled", False):
        target_layers = resolve_target_layers(cfg, section_key="post_layer_intervention", warn=True)
        dir_entries = _normalize_directions_config(post_layer_cfg)
        for slot_idx, entry in enumerate(dir_entries[:MAX_DIRS]):
            path = entry.get("path", "")
            global_alpha = float(entry.get("alpha", 0.0))
            per_layer_alphas = entry.get("alpha_per_layer", {})
            label = entry.get("label", f"slot_{slot_idx}")
            if not path or not Path(path).exists():
                continue
            directions = torch.load(path, weights_only=True, map_location="cpu")
            stacked = None
            if isinstance(directions, dict) and "direction" in directions:
                v = directions["direction"]
                if isinstance(v, torch.Tensor) and v.dim() == 2:
                    stacked = v
            for i in target_layers:
                if i >= len(layers):
                    continue
                layer = layers[i]
                if not hasattr(layer, "_post_layer_dirs_p"):
                    continue
                d = None
                if stacked is not None and i < stacked.shape[0]:
                    d = stacked[i].float()
                else:
                    key = f"layer_{i}" if f"layer_{i}" in directions else str(i)
                    if key in directions:
                        d = directions[key].float()
                if d is not None:
                    d = d / (d.norm() + 1e-8)
                    layer._post_layer_dirs_p[p][slot_idx].copy_(
                        d.to(layer._post_layer_dirs_p.device)
                    )
                    alpha = float(per_layer_alphas.get(str(i), global_alpha))
                    layer._post_layer_alphas_p[p][slot_idx] = alpha
            alpha_desc = f"per-layer ({len(per_layer_alphas)} layers)" if per_layer_alphas else f"{global_alpha:.2f}"
            logger.info(
                "[intervention] [profile %d] Loaded post-layer dir slot %d (%s) from %s (alpha=%s)",
                p, slot_idx, label, path, alpha_desc,
            )

    # intervention_pre_attn: load pre-attention direction(s)
    pre_attn_cfg = cfg.get("pre_attn_intervention", {})
    if any(hasattr(lyr, "_pre_attn_dirs_p") for lyr in layers):
        from sglang.srt.capture import pre_attn_multi

        n = pre_attn_multi.apply(layers, cfg, p)  # raises CaptureConfigError on refusal (fatal at startup)
        if n:
            logger.info("[intervention] [profile %d] Loaded pre-attn rank-%d directions on %d layers",
                        p, layers[0]._pre_attn_dirs_p.shape[1], n)
    elif isinstance(pre_attn_cfg, dict) and "directions" in pre_attn_cfg:
        raise CaptureConfigError(
            "pre_attn_intervention.directions needs a server started with "
            "pre_attn_intervention.max_directions > 1 (the rank-1 path reads direction_path only)")
    elif isinstance(pre_attn_cfg, dict) and pre_attn_cfg.get("enabled", False):
        target_layers = resolve_target_layers(cfg, section_key="pre_attn_intervention", warn=True)
        pa_path = pre_attn_cfg.get("direction_path", "")
        pa_alpha_raw = pre_attn_cfg.get("alpha", 0.0)
        pa_alpha = 0.0 if isinstance(pa_alpha_raw, str) else float(pa_alpha_raw)
        pa_per_layer = pre_attn_cfg.get("alpha_per_layer", {})
        if pa_path and Path(pa_path).exists():
            directions = torch.load(pa_path, weights_only=True, map_location="cpu")
            stacked = None
            if isinstance(directions, torch.Tensor) and directions.dim() == 2:
                stacked = directions
            elif isinstance(directions, dict) and "direction" in directions:
                v = directions["direction"]
                if isinstance(v, torch.Tensor) and v.dim() == 2:
                    stacked = v
            for i in target_layers:
                if i >= len(layers):
                    continue
                layer = layers[i]
                if not hasattr(layer, "_pre_attn_direction_p"):
                    continue
                d = None
                if stacked is not None and i < stacked.shape[0]:
                    d = stacked[i].float()
                elif isinstance(directions, dict):
                    key = f"layer_{i}" if f"layer_{i}" in directions else str(i)
                    if key in directions:
                        d = directions[key].float()
                if d is not None:
                    d = d / (d.norm() + 1e-8)
                    layer._pre_attn_direction_p[p].copy_(
                        d.to(layer._pre_attn_direction_p.device)
                    )
                    alpha = float(pa_per_layer.get(str(i), pa_alpha))
                    layer._pre_attn_alpha_p[p] = alpha
            alpha_desc = f"per-layer ({len(pa_per_layer)} layers)" if pa_per_layer else f"{pa_alpha:.2f}"
            logger.info(
                "[intervention] [profile %d] Loaded pre-attn direction from %s (alpha=%s)",
                p, pa_path, alpha_desc,
            )

"""CUDA-Graph-Compatible Capture — in-graph accumulation functions.

All functions operate on pre-registered buffers at fixed addresses.
No heap allocations, no Python control flow, no CPU sync during graph replay.
Every intermediate is written into a pre-allocated scratch buffer.

IMPORTANT CONSTRAINT (stream_kv): capture_mla_latent runs on a secondary
CUDA stream (stream_kv) during multi-stream overlap. On this stream,
multiple scatter_add_ calls to DIFFERENT buffers are safe (each targets a
distinct address range with no ordering dependency). Multiple writes to the
SAME buffer risk corruption due to missing dependency edges in the CUDA
graph's internal DAG. Validated empirically: dual scatter_add_ to
_mla_accum + _mla_count (different tensors) produces correct results
across 4,204 requests on 8×H100 with CUDA graphs enabled.
capture_routing, capture_residual, capture_dla run on the main stream and
are not subject to this constraint.
"""

from __future__ import annotations

import torch
import torch.nn as nn


@torch.no_grad()
def capture_routing(
    gate: nn.Module, logits: torch.Tensor, req_pool_indices: torch.Tensor | None = None
) -> None:
    """capture_gate_logits: Expert routing mean + max + frequency accumulation.

    Called from MoEGate.forward() after logits are computed.
    Runs on MAIN stream (after prepare_mlp gather). Full multi-op logic safe.

    Parallel capture: when accumulators are 2D [max_slots, n_experts], each
    token's routing logits are scatter-added into the slot indexed by
    req_pool_indices. Mean is computed at flush time (sum / count).
    """
    if not hasattr(gate, "_routing_accum"):
        return

    bs = logits.shape[0]
    if bs > gate._routing_logits_f32.shape[0]:
        return

    accum = gate._routing_accum
    is_parallel = accum.dim() == 2

    # Cast logits to f32 into pre-allocated buffer (no alloc)
    logits_f32 = gate._routing_logits_f32[:bs]
    logits_f32.copy_(logits)

    if is_parallel and req_pool_indices is not None and req_pool_indices.shape[0] >= bs:
        # Per-slot sum accumulation via scatter_add_
        idx = req_pool_indices[:bs].unsqueeze(1).expand_as(logits_f32)
        accum.scatter_add_(0, idx, logits_f32)

        # Per-slot count
        ones = gate._routing_count_ones[:bs]
        gate._routing_count.scatter_add_(
            0, req_pool_indices[:bs].unsqueeze(1), ones
        )

        # Per-slot max: scatter via torch.maximum on gathered rows
        # For max, we must update each slot individually. Use index_put with reduce='amax'
        # Not available in all torch versions. Fall back to no per-slot max in parallel mode.
        # (Max is computed at flush time by scanning the slot)

        # Top-k frequency via iterative torch.max (graph-safe, no internal workspace).
        # torch.topk is unsafe (radix sort workspace allocation).
        topk_k = gate._routing_topk_k
        topk_indices = gate._routing_topk_indices[:bs]
        iter_val = gate._routing_iter_max_val[:bs]
        iter_idx = gate._routing_iter_max_idx[:bs]
        for ki in range(topk_k):
            torch.max(logits_f32, dim=-1, out=(iter_val, iter_idx))
            topk_indices[:, ki].copy_(iter_idx)
            logits_f32.scatter_(1, iter_idx.unsqueeze(1), -1e30)

        topk_flat = topk_indices.reshape(-1)
        slot_2d = gate._routing_slot_flat[:bs * topk_k].view(bs, topk_k)
        slot_2d.copy_(req_pool_indices[:bs].unsqueeze(1).expand(bs, topk_k))
        slot_flat = gate._routing_slot_flat[:bs * topk_k]
        ones_buf = gate._routing_ones_buf[:bs * topk_k]
        gate._routing_topk_accum.index_put_(
            (slot_flat, topk_flat), ones_buf, accumulate=True
        )
    elif is_parallel:
        # Parallel mode but no req_pool_indices (CUDA graph warmup) — skip
        return
    else:
        # Legacy single-slot Welford mean accumulation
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

        # Top-k frequency via iterative torch.max (graph-safe).
        topk_k = gate._routing_topk_k
        topk_indices = gate._routing_topk_indices[:bs]
        iter_val = gate._routing_iter_max_val[:bs]
        iter_idx = gate._routing_iter_max_idx[:bs]
        for ki in range(topk_k):
            torch.max(logits_f32, dim=-1, out=(iter_val, iter_idx))
            topk_indices[:, ki].copy_(iter_idx)
            logits_f32.scatter_(1, iter_idx.unsqueeze(1), -1e30)

        ones_buf = gate._routing_ones_buf[:bs * topk_k]
        gate._routing_topk_accum.scatter_add_(
            0, topk_indices.reshape(-1), ones_buf,
        )


@torch.no_grad()
def capture_residual(
    layer: nn.Module, hidden_states: torch.Tensor, req_pool_indices: torch.Tensor | None = None
) -> None:
    """capture_layer_output: Residual stream mean + per-token streaming.

    Called from DecoderLayer.forward() after MoE processing.
    Runs on MAIN stream. Full multi-op logic safe.

    Parallel capture: when accumulators are 2D [max_slots, dim], each token's
    contribution is scatter-added into the slot indexed by req_pool_indices.
    """
    if hasattr(layer, "_residual_accum"):
        accum = layer._residual_accum
        is_parallel = accum.dim() == 2
        hidden_size = accum.shape[1] if is_parallel else accum.shape[0]

        bs = hidden_states.shape[0]
        max_tokens = layer._capture_hs_f32.shape[0]
        if bs > max_tokens:
            return

        hs_f32 = layer._capture_hs_f32[:bs]

        # MHC 3D tensor [tokens, hc_mult, hidden_size] — reduce via unrolled sum
        # (allocation-free, CUDA-graph-safe: only copy_/add_/div_ on fixed addresses)
        if hidden_states.dim() == 3 and hidden_states.shape[-1] == hidden_size:
            hc_mult = hidden_states.shape[1]
            hs_f32.copy_(hidden_states[:, 0, :])
            for hc_i in range(1, hc_mult):
                hs_f32.add_(hidden_states[:, hc_i, :])
            hs_f32.div_(hc_mult)
        else:
            hs_f32.copy_(hidden_states[:bs])

        if is_parallel and req_pool_indices is not None:
            if req_pool_indices.shape[0] >= bs:
                idx = req_pool_indices[:bs].unsqueeze(1).expand_as(hs_f32)
                accum.scatter_add_(0, idx, hs_f32)
                ones = layer._residual_count_ones[:bs]
                layer._residual_count.scatter_add_(
                    0, req_pool_indices[:bs].unsqueeze(1), ones
                )
        elif is_parallel:
            pass  # CUDA graph warmup — skip
        else:
            mean_buf = layer._residual_mean_buf
            torch.mean(hs_f32, dim=0, out=mean_buf)

            layer._residual_count.add_(1)
            mean_buf.sub_(layer._residual_accum)
            mean_buf.div_(layer._residual_count)
            layer._residual_accum.add_(mean_buf)

    if hasattr(layer, "_residual_stream_buf"):
        hidden_size = layer._residual_stream_buf.shape[1]
        n = min(hidden_states.shape[0], layer._residual_stream_buf.shape[0])
        if hidden_states.dim() == 3 and hidden_states.shape[-1] == hidden_size:
            # Unrolled mean into f32 scratch then copy to bf16 stream buf
            scratch = layer._capture_hs_f32[:n]
            hc_mult = hidden_states.shape[1]
            scratch.copy_(hidden_states[:n, 0, :])
            for hc_i in range(1, hc_mult):
                scratch.add_(hidden_states[:n, hc_i, :])
            scratch.div_(hc_mult)
            layer._residual_stream_buf[:n].copy_(scratch)
        else:
            layer._residual_stream_buf[:n].copy_(hidden_states[:n])


@torch.no_grad()
def capture_mla_latent(
    attn_module: nn.Module, qkv_latent: torch.Tensor, req_pool_indices: torch.Tensor | None = None
) -> None:
    """capture_mla_latent: Snapshot first token's KV latent into a fixed buffer.

    Called from MLA attention after fused_qkv_a_proj_with_mqa computation.
    Runs on STREAM_KV (secondary stream) — single-op constraint applies.
    Only ONE write to external memory allowed per replay.

    This function performs a single copy_() into _mla_snapshot. The actual
    accumulation into _mla_accum is deferred to accumulate_mla_snapshot(),
    which runs on the MAIN stream after self_attn returns (stream_kv has
    been synced by then via wait_stream).
    """
    if not hasattr(attn_module, "_mla_snapshot"):
        return

    kv_rank = attn_module._mla_snapshot.shape[0]
    attn_module._mla_snapshot.copy_(qkv_latent[0, :kv_rank])


@torch.no_grad()
def accumulate_mla_snapshot(
    attn_module: nn.Module, req_pool_indices: torch.Tensor | None = None
) -> None:
    """Accumulate the MLA latent snapshot into running sum accumulators.

    Called from DecoderLayer.forward() on the MAIN stream, after self_attn
    returns (stream_kv sync guarantees _mla_snapshot is visible). Full
    multi-op logic is safe on the main stream.
    """
    if not hasattr(attn_module, "_mla_accum") or not hasattr(attn_module, "_mla_snapshot"):
        return

    accum = attn_module._mla_accum
    snapshot = attn_module._mla_snapshot
    is_parallel = accum.dim() == 2

    if is_parallel and req_pool_indices is not None:
        kv_rank = accum.shape[1]
        val_scratch = attn_module._mla_val_scratch
        val_scratch[0].copy_(snapshot[:kv_rank])
        idx = req_pool_indices[0:1].unsqueeze(1).expand(1, kv_rank)
        accum.scatter_add_(0, idx, val_scratch)
        ones = attn_module._mla_count_ones[:1]
        attn_module._mla_count.scatter_add_(
            0, req_pool_indices[0:1].unsqueeze(1), ones
        )
    elif is_parallel:
        return
    else:
        kv_rank = accum.shape[0]
        attn_module._mla_accum.add_(snapshot[:kv_rank])
        attn_module._mla_count.add_(1)


@torch.no_grad()
def capture_head_probe(
    attn_module: nn.Module, attn_output: torch.Tensor, req_pool_indices: torch.Tensor | None = None
) -> None:
    """capture_head_norms: Per-head attention output norm accumulation.

    Called from MQALayer.forward() after attention + inverse rope, before
    group reshape. Input shape: [tokens, n_local_heads, head_dim].
    Runs on MAIN stream. Full multi-op logic safe.

    Parallel capture: _head_norms is [max_slots, n_heads]. Each token's
    head norm is scatter-added into its slot. Mean computed at flush.
    """
    if not hasattr(attn_module, "_head_norms"):
        return

    bs = attn_output.shape[0]
    if bs > attn_module._head_o_f32.shape[0]:
        return

    head_norms = attn_module._head_norms
    is_parallel = head_norms.dim() == 2

    o_f32 = attn_module._head_o_f32[:bs]
    o_f32.copy_(attn_output)

    norms_buf = attn_module._head_norms_buf[:bs]
    o_f32.pow_(2)
    torch.sum(o_f32, dim=-1, out=norms_buf)
    norms_buf.sqrt_()

    if is_parallel and req_pool_indices is not None and req_pool_indices.shape[0] >= bs:
        # Per-slot sum accumulation
        n_heads = head_norms.shape[1]
        idx = req_pool_indices[:bs].unsqueeze(1).expand(bs, n_heads)
        head_norms.scatter_add_(0, idx, norms_buf)
        ones = attn_module._head_count_ones[:bs]
        attn_module._head_count.scatter_add_(
            0, req_pool_indices[:bs].unsqueeze(1), ones
        )
        # Max: scatter maximum (best-effort via sequential for now)
        max_buf = attn_module._head_max_buf
        torch.amax(norms_buf, dim=0, out=max_buf)
        torch.maximum(attn_module._head_max, max_buf, out=attn_module._head_max)
    elif is_parallel:
        return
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
    """Capture expert selection frequency histograms after top-k routing.

    Called from DeepseekV2MoE.forward*() after self.topk() produces topk_output.

    Accumulates per-expert selection frequency (unweighted and weighted) into
    histogram buffers. No overwrite semantics — every token contributes.

    Legacy mode: freq/wfreq are 1D [num_experts].
    Parallel mode: freq/wfreq are 2D [max_slots, num_experts], indexed by
    req_pool_indices via index_put_ with accumulate=True.
    """
    if not hasattr(gate, "_capture_expert_sel_freq"):
        return

    freq_buf = gate._capture_expert_sel_freq
    is_parallel = freq_buf.dim() == 2

    bs = topk_ids.shape[0]
    topk = topk_ids.shape[1]

    max_tokens = gate._capture_expert_sel_ones.shape[0] // topk
    if bs > max_tokens:
        return

    if is_parallel and req_pool_indices is not None and req_pool_indices.shape[0] >= bs:
        rpi = req_pool_indices[:bs]
        slot_2d = gate._capture_expert_sel_slot_flat[:bs * topk].view(bs, topk)
        slot_2d.copy_(rpi.unsqueeze(1).expand(bs, topk))
        slot_flat = gate._capture_expert_sel_slot_flat[:bs * topk]
        expert_flat = gate._capture_expert_sel_ids_buf[:bs * topk]
        expert_flat.copy_(topk_ids[:bs].reshape(-1))
        ones_flat = gate._capture_expert_sel_ones[:bs * topk]
        freq_buf.index_put_((slot_flat, expert_flat), ones_flat, accumulate=True)
        weight_flat = gate._capture_expert_sel_weights_buf[:bs * topk]
        weight_flat.copy_(topk_weights[:bs].reshape(-1))
        gate._capture_expert_sel_wfreq.index_put_(
            (slot_flat, expert_flat), weight_flat, accumulate=True,
        )
        ones_count = gate._capture_expert_sel_count_ones[:bs]
        gate._capture_expert_sel_count.scatter_add_(0, rpi.unsqueeze(1), ones_count)
    elif is_parallel:
        return
    else:
        expert_flat = gate._capture_expert_sel_ids_buf[:bs * topk]
        expert_flat.copy_(topk_ids[:bs].reshape(-1))
        ones_flat = gate._capture_expert_sel_ones[:bs * topk]
        freq_buf.scatter_add_(0, expert_flat, ones_flat)
        weight_flat = gate._capture_expert_sel_weights_buf[:bs * topk]
        weight_flat.copy_(topk_weights[:bs].reshape(-1))
        gate._capture_expert_sel_wfreq.scatter_add_(0, expert_flat, weight_flat)
        gate._capture_expert_sel_count.add_(bs)


@torch.no_grad()
def capture_pre_attn(
    layer: nn.Module, hidden_states: torch.Tensor, req_pool_indices: torch.Tensor | None = None
) -> None:
    """Capture pre-attention hidden state mean (post-attention-layernorm, pre-MLA).

    Called from DecoderLayer.forward() after input_layernorm, before self_attn.
    Runs on MAIN stream. Full multi-op logic safe.

    Parallel capture: scatter_add_ into per-slot accumulators [max_slots, hidden_size].
    """
    if not hasattr(layer, "_capture_pre_attn_accum"):
        return

    accum = layer._capture_pre_attn_accum
    is_parallel = accum.dim() == 2

    bs = hidden_states.shape[0]
    max_tokens = layer._capture_pre_attn_hs_f32.shape[0]
    if bs > max_tokens:
        return

    hs_f32 = layer._capture_pre_attn_hs_f32[:bs]
    hs_f32.copy_(hidden_states[:bs])

    if is_parallel and req_pool_indices is not None:
        if req_pool_indices.shape[0] < bs:
            return
        idx = req_pool_indices[:bs].unsqueeze(1).expand_as(hs_f32)
        accum.scatter_add_(0, idx, hs_f32)
        ones = layer._capture_pre_attn_count_ones[:bs]
        layer._capture_pre_attn_count.scatter_add_(
            0, req_pool_indices[:bs].unsqueeze(1), ones
        )
    elif is_parallel:
        return
    else:
        mean_buf = layer._capture_pre_attn_mean_buf
        torch.mean(hs_f32, dim=0, out=mean_buf)

        layer._capture_pre_attn_count.add_(1)
        mean_buf.sub_(layer._capture_pre_attn_accum)
        mean_buf.div_(layer._capture_pre_attn_count)
        layer._capture_pre_attn_accum.add_(mean_buf)


@torch.no_grad()
def capture_pre_moe(
    layer: nn.Module, hidden_states: torch.Tensor, req_pool_indices: torch.Tensor | None = None
) -> None:
    """Capture pre-MoE hidden state mean (post-MLP-layernorm, pre-MoE dispatch).

    Called from DecoderLayer.forward() after post_attention_layernorm and
    residual intervention, before MoE dispatch. Corresponds to the exact
    point where intervention_pre_moe would fire.
    Runs on MAIN stream. Full multi-op logic safe.

    Parallel capture: scatter_add_ into per-slot accumulators [max_slots, hidden_size].
    """
    if not hasattr(layer, "_capture_pre_moe_accum"):
        return

    accum = layer._capture_pre_moe_accum
    is_parallel = accum.dim() == 2

    bs = hidden_states.shape[0]
    max_tokens = layer._capture_pre_moe_hs_f32.shape[0]
    if bs > max_tokens:
        return

    hs_f32 = layer._capture_pre_moe_hs_f32[:bs]
    hs_f32.copy_(hidden_states[:bs])

    if is_parallel and req_pool_indices is not None:
        if req_pool_indices.shape[0] < bs:
            return
        idx = req_pool_indices[:bs].unsqueeze(1).expand_as(hs_f32)
        accum.scatter_add_(0, idx, hs_f32)
        ones = layer._capture_pre_moe_count_ones[:bs]
        layer._capture_pre_moe_count.scatter_add_(
            0, req_pool_indices[:bs].unsqueeze(1), ones
        )
    elif is_parallel:
        return
    else:
        mean_buf = layer._capture_pre_moe_mean_buf
        torch.mean(hs_f32, dim=0, out=mean_buf)

        layer._capture_pre_moe_count.add_(1)
        mean_buf.sub_(layer._capture_pre_moe_accum)
        mean_buf.div_(layer._capture_pre_moe_count)
        layer._capture_pre_moe_accum.add_(mean_buf)


@torch.no_grad()
def capture_dla(
    layer: nn.Module, hidden_states: torch.Tensor, req_pool_indices: torch.Tensor | None = None
) -> None:
    """capture_logit_attr: Direct Logit Attribution — last token only.

    Projects the LAST token's hidden state through unembedding vectors
    for target tokens.
    Runs on MAIN stream. Full multi-op logic safe.

    Parallel capture: DLA is inherently single-request (last token = end of sequence).
    In parallel mode, _dla_scores is [max_slots, n_targets] and we write into
    the slot of the last token's request. During decode, each token belongs to
    exactly one request, so the last token in the batch may belong to any slot.
    """
    if not (hasattr(layer, "_dla_unembed_rows") and hasattr(layer, "_dla_scores")):
        return

    scores = layer._dla_scores
    is_parallel = scores.dim() == 2

    # Cast last token to f32 into scratch buffer
    last_f32 = layer._dla_last_f32
    last_f32.copy_(hidden_states[-1])

    if is_parallel and req_pool_indices is not None:
        # Graph-safe: compute into scratch then scatter into slot
        n_targets = scores.shape[1]
        scratch = layer._dla_scratch_scores
        torch.mv(layer._dla_unembed_rows, last_f32, out=scratch)
        # Scatter: scores[slot, :] = scratch
        idx = req_pool_indices[-1:].unsqueeze(1).expand(1, n_targets)
        scores.scatter_(0, idx, scratch.unsqueeze(0))
    elif is_parallel:
        return
    else:
        torch.mv(layer._dla_unembed_rows, last_f32, out=scores)

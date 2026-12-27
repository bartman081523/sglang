"""Capture Manager — flush logic, disk writer, schema validation.

Handles the between-request flush: copies GPU buffers to pinned host memory,
validates data integrity (contamination check), zeros buffers, and enqueues
for background disk write.
"""

from __future__ import annotations

import hashlib
import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed
import torch.nn as nn

logger = logging.getLogger(__name__)

_model: nn.Module | None = None
_num_layers: int = 0
_n_experts: int = 256
_hidden_size: int = 4096
_kv_rank: int = 0
_residual_stream_layers: set[int] = set()
_flush_count: int = 0
_output_dir: Path = Path("/tmp/instrument_data")
_write_queue: queue.Queue = queue.Queue(maxsize=64)
_writer_thread: threading.Thread | None = None


def init_flush_system(model: nn.Module, cfg: dict[str, Any]) -> None:
    """Initialize the flush/write system. Called once after buffer registration."""
    global _model, _num_layers, _n_experts, _hidden_size, _kv_rank
    global _residual_stream_layers, _output_dir, _writer_thread

    _model = model
    model_inner = getattr(model, "model", model)
    _num_layers = len(list(model_inner.layers))

    config = getattr(model, "config", getattr(model_inner, "config", None))
    if config is not None:
        _n_experts = getattr(config, "n_routed_experts", getattr(config, "num_experts", 256))
        _hidden_size = getattr(config, "hidden_size", 4096)
        _kv_rank = getattr(config, "kv_lora_rank", 0)

    _residual_stream_layers = set(cfg.get("residual_stream_layers", cfg.get("e2_stream_layers", [21, 23, 55, 57, 59, 60])))
    _output_dir = Path(cfg.get("output_dir", "/tmp/instrument_data"))
    _output_dir.mkdir(parents=True, exist_ok=True)

    _writer_thread = threading.Thread(
        target=_disk_writer_loop, args=(_output_dir,), daemon=True, name="capture-writer"
    )
    _writer_thread.start()

    logger.info(
        "[capture] Flush system initialized: %d layers, %d experts, output=%s",
        _num_layers,
        _n_experts,
        _output_dir,
    )


def flush_capture_buffers(
    request_id: str,
    input_len: int,
    req_pool_idx: int | None = None,
    prompt_text: str | None = "",
) -> None:
    """Flush all capture buffers for a completed request.

    Copies GPU buffers to pinned host memory (non-blocking), zeros the
    flushed slot, enqueues for async disk write.

    In parallel capture mode (accumulators are 2D), reads a single row
    indexed by req_pool_idx, computes mean from sum/count, and zeros only
    that row. No contamination detection needed.

    In legacy mode (accumulators are 1D), reads/zeros all buffers and
    performs the contamination check.
    """
    global _flush_count

    if _model is None:
        return

    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        torch.distributed.barrier()

    if prompt_text is None:
        prompt_text = ""

    model_inner = getattr(_model, "model", _model)
    layers = list(model_inner.layers)
    _flush_count += 1

    # Detect parallel mode from first gate's accumulator shape
    first_gate = None
    for layer in layers:
        first_gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if first_gate is not None and hasattr(first_gate, "_routing_accum"):
            break
    is_parallel = (
        first_gate is not None
        and hasattr(first_gate, "_routing_accum")
        and first_gate._routing_accum.dim() == 2
    )

    if is_parallel:
        _flush_parallel(request_id, input_len, req_pool_idx, layers, prompt_text=prompt_text)
    else:
        _flush_legacy(request_id, input_len, layers, prompt_text=prompt_text)


def _flush_parallel(
    request_id: str,
    input_len: int,
    req_pool_idx: int | None,
    layers: list,
    *,
    prompt_text: str = "",
) -> None:
    """Parallel-mode flush: read single slot, compute mean, zero slot."""
    if req_pool_idx is None:
        logger.warning("[capture] Parallel flush called without req_pool_idx, skipping %s", request_id)
        return

    s = req_pool_idx  # slot index

    routing_mean = torch.empty(_num_layers, _n_experts, dtype=torch.float32, pin_memory=True)
    routing_topk_freq = torch.empty(_num_layers, _n_experts, dtype=torch.float32, pin_memory=True)
    residual_mean = torch.empty(_num_layers, _hidden_size, dtype=torch.float32, pin_memory=True)
    if _kv_rank > 0:
        mla_mean = torch.empty(_num_layers, _kv_rank, dtype=torch.float32, pin_memory=True)
    else:
        mla_mean = None
    pre_moe_mean = torch.empty(_num_layers, _hidden_size, dtype=torch.float32, pin_memory=True)
    has_pre_moe = False
    pre_attn_mean = torch.empty(_num_layers, _hidden_size, dtype=torch.float32, pin_memory=True)
    has_pre_attn = False
    dla_scores = None
    expert_sel: dict[int, dict[str, torch.Tensor]] = {}

    for i, layer in enumerate(layers):
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is not None and hasattr(gate, "_routing_accum"):
            count = gate._routing_count[s].item()
            if count > 0:
                routing_mean[i].copy_(gate._routing_accum[s], non_blocking=True)
                routing_mean[i].div_(count)
            else:
                routing_mean[i].zero_()
            routing_topk_freq[i].copy_(gate._routing_topk_accum[s], non_blocking=True)

        if gate is not None and hasattr(gate, "_capture_expert_sel_freq") and gate._capture_expert_sel_freq.dim() == 2:
            n_tokens = gate._capture_expert_sel_count[s].item()
            if n_tokens > 0:
                n_exp = gate._capture_expert_sel_freq.shape[1]
                freq_buf = torch.empty(n_exp, dtype=torch.float32, pin_memory=True)
                wfreq_buf = torch.empty(n_exp, dtype=torch.float32, pin_memory=True)
                freq_buf.copy_(gate._capture_expert_sel_freq[s], non_blocking=True)
                wfreq_buf.copy_(gate._capture_expert_sel_wfreq[s], non_blocking=True)
                expert_sel[i] = {"freq": freq_buf, "weighted_freq": wfreq_buf, "token_count": n_tokens}

        if hasattr(layer, "_residual_accum"):
            count = layer._residual_count[s].item()
            if count > 0:
                residual_mean[i].copy_(layer._residual_accum[s], non_blocking=True)
                residual_mean[i].div_(count)
            else:
                residual_mean[i].zero_()

        if hasattr(layer, "_capture_pre_moe_accum") and layer._capture_pre_moe_accum.dim() == 2:
            count = layer._capture_pre_moe_count[s].item()
            if count > 0:
                pre_moe_mean[i].copy_(layer._capture_pre_moe_accum[s], non_blocking=True)
                pre_moe_mean[i].div_(count)
            else:
                pre_moe_mean[i].zero_()
            has_pre_moe = True

        if hasattr(layer, "_capture_pre_attn_accum") and layer._capture_pre_attn_accum.dim() == 2:
            count = layer._capture_pre_attn_count[s].item()
            if count > 0:
                pre_attn_mean[i].copy_(layer._capture_pre_attn_accum[s], non_blocking=True)
                pre_attn_mean[i].div_(count)
            else:
                pre_attn_mean[i].zero_()
            has_pre_attn = True

        attn = getattr(layer, "self_attn", getattr(layer, "attn", None))
        if attn is not None and hasattr(attn, "_mla_accum") and attn._mla_accum.dim() == 2:
            count = attn._mla_count[s].item() if hasattr(attn, "_mla_count") else 0
            if count > 0:
                mla_mean[i].copy_(attn._mla_accum[s], non_blocking=True)
                mla_mean[i].div_(count)
            else:
                mla_mean[i].zero_()

        if hasattr(layer, "_dla_scores") and layer._dla_scores.dim() == 2:
            if dla_scores is None:
                n_targets = layer._dla_scores.shape[1]
                dla_scores = torch.empty(_num_layers, n_targets, dtype=torch.float32, pin_memory=True)
            dla_scores[i].copy_(layer._dla_scores[s], non_blocking=True)

    torch.cuda.synchronize()

    # Zero only this slot's rows
    for layer in layers:
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is not None and hasattr(gate, "_routing_accum"):
            gate._routing_accum[s].zero_()
            gate._routing_count[s].zero_()
            gate._routing_topk_accum[s].zero_()
        if gate is not None and hasattr(gate, "_capture_expert_sel_freq") and gate._capture_expert_sel_freq.dim() == 2:
            gate._capture_expert_sel_freq[s].zero_()
            gate._capture_expert_sel_wfreq[s].zero_()
            gate._capture_expert_sel_count[s].zero_()
        if hasattr(layer, "_residual_accum"):
            layer._residual_accum[s].zero_()
            layer._residual_count[s].zero_()
        if hasattr(layer, "_capture_pre_moe_accum") and layer._capture_pre_moe_accum.dim() == 2:
            layer._capture_pre_moe_accum[s].zero_()
            layer._capture_pre_moe_count[s].zero_()
        if hasattr(layer, "_capture_pre_attn_accum") and layer._capture_pre_attn_accum.dim() == 2:
            layer._capture_pre_attn_accum[s].zero_()
            layer._capture_pre_attn_count[s].zero_()
        attn = getattr(layer, "self_attn", getattr(layer, "attn", None))
        if attn is not None and hasattr(attn, "_mla_accum") and attn._mla_accum.dim() == 2:
            attn._mla_accum[s].zero_()
            if hasattr(attn, "_mla_count"):
                attn._mla_count[s].zero_()
        if hasattr(layer, "_dla_scores") and layer._dla_scores.dim() == 2:
            layer._dla_scores[s].zero_()

    payload: dict[str, Any] = {
        "schema_version": 6,
        "request_id": request_id,
        "input_len": input_len,
        "flush_idx": _flush_count,
        "timestamp": time.time(),
        "req_pool_idx": req_pool_idx,
        "prompt_hash": hashlib.sha256(prompt_text.encode()).hexdigest(),
        "prompt_text": prompt_text,
        "routing_mean": routing_mean.clone(),
        "routing_topk_freq": routing_topk_freq.clone(),
        "residual_mean": residual_mean.clone(),
    }
    if mla_mean is not None:
        payload["mla_mean"] = mla_mean.clone()
    if has_pre_moe:
        payload["pre_moe_mean"] = pre_moe_mean.clone()
    if has_pre_attn:
        payload["pre_attn_mean"] = pre_attn_mean.clone()
    if dla_scores is not None:
        payload["dla_scores"] = dla_scores.clone()
    if expert_sel:
        payload["expert_sel"] = {
            k: {"freq": v["freq"].clone(), "weighted_freq": v["weighted_freq"].clone(), "token_count": v["token_count"]}
            for k, v in expert_sel.items()
        }

    try:
        _write_queue.put_nowait(payload)
    except queue.Full:
        logger.warning("[capture] Write queue full, dropping request %s", request_id)


def _flush_legacy(request_id: str, input_len: int, layers: list, *, prompt_text: str = "") -> None:
    """Legacy single-slot flush with contamination detection."""
    contaminated = False

    # Contamination check (single-request concurrency validation)
    for i, layer in enumerate(layers):
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is not None and hasattr(gate, "_routing_count"):
            if hasattr(gate, "_routing_prefill_count"):
                observed_chunks = gate._routing_prefill_count.item()
            else:
                observed_chunks = gate._routing_count.item()
            expected_chunks = (input_len + 8191) // 8192
            if observed_chunks > expected_chunks + 1:
                logger.error(
                    "[capture] CONTAMINATION on layer %d: %d prefill chunks observed, "
                    "%d expected (input_len=%d). Multi-request batch detected.",
                    i,
                    observed_chunks,
                    expected_chunks,
                    input_len,
                )
                contaminated = True
            break

    # Pre-allocate pinned host tensors
    routing_mean = torch.empty(_num_layers, _n_experts, dtype=torch.float32, pin_memory=True)
    routing_topk_freq = torch.empty(_num_layers, _n_experts, dtype=torch.float32, pin_memory=True)
    routing_max = torch.empty(_num_layers, _n_experts, dtype=torch.float32, pin_memory=True)
    residual_mean = torch.empty(_num_layers, _hidden_size, dtype=torch.float32, pin_memory=True)
    if _kv_rank > 0:
        mla_mean = torch.empty(_num_layers, _kv_rank, dtype=torch.float32, pin_memory=True)
    else:
        mla_mean = None
    pre_moe_mean = torch.empty(_num_layers, _hidden_size, dtype=torch.float32, pin_memory=True)
    has_pre_moe = False
    pre_attn_mean = torch.empty(_num_layers, _hidden_size, dtype=torch.float32, pin_memory=True)
    has_pre_attn = False
    dla_scores = None

    # Non-blocking copies from GPU
    for i, layer in enumerate(layers):
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is not None and hasattr(gate, "_routing_accum"):
            routing_mean[i].copy_(gate._routing_accum, non_blocking=True)
            routing_topk_freq[i].copy_(gate._routing_topk_accum, non_blocking=True)
            routing_max[i].copy_(gate._routing_max, non_blocking=True)

        if hasattr(layer, "_residual_accum"):
            residual_mean[i].copy_(layer._residual_accum, non_blocking=True)

        if hasattr(layer, "_capture_pre_moe_accum"):
            pre_moe_mean[i].copy_(layer._capture_pre_moe_accum, non_blocking=True)
            has_pre_moe = True

        if hasattr(layer, "_capture_pre_attn_accum"):
            pre_attn_mean[i].copy_(layer._capture_pre_attn_accum, non_blocking=True)
            has_pre_attn = True

        attn = getattr(layer, "self_attn", getattr(layer, "attn", None))
        if attn is not None and hasattr(attn, "_mla_accum"):
            count = attn._mla_count.item() if hasattr(attn, "_mla_count") else 0
            if count > 0:
                mla_mean[i].copy_(attn._mla_accum, non_blocking=True)
                mla_mean[i].div_(count)
            else:
                mla_mean[i].zero_()

        if hasattr(layer, "_dla_scores"):
            if dla_scores is None:
                n_targets = layer._dla_scores.shape[0]
                dla_scores = torch.empty(
                    _num_layers, n_targets, dtype=torch.float32, pin_memory=True
                )
            dla_scores[i].copy_(layer._dla_scores, non_blocking=True)

    # capture_layer_output streaming (selected layers)
    residual_stream: dict[int, torch.Tensor] = {}
    n_prefill = min(input_len, 8192)
    for layer_idx in _residual_stream_layers:
        if layer_idx < len(layers) and hasattr(layers[layer_idx], "_residual_stream_buf"):
            buf = torch.empty(n_prefill, _hidden_size, dtype=torch.bfloat16, pin_memory=True)
            buf.copy_(layers[layer_idx]._residual_stream_buf[:n_prefill], non_blocking=True)
            residual_stream[layer_idx] = buf

    # capture_head_norms (selected layers)
    head_norms: dict[int, torch.Tensor] = {}
    head_max: dict[int, torch.Tensor] = {}
    for i, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", getattr(layer, "attn", None))
        if attn is not None and hasattr(attn, "_head_norms"):
            n_heads = attn._head_norms.shape[0]
            norms_buf = torch.empty(n_heads, dtype=torch.float32, pin_memory=True)
            max_buf = torch.empty(n_heads, dtype=torch.float32, pin_memory=True)
            norms_buf.copy_(attn._head_norms, non_blocking=True)
            max_buf.copy_(attn._head_max, non_blocking=True)
            head_norms[i] = norms_buf
            head_max[i] = max_buf

    # Expert selection histograms (per-layer)
    expert_sel: dict[int, dict[str, Any]] = {}
    for i, layer in enumerate(layers):
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is not None and hasattr(gate, "_capture_expert_sel_freq"):
            n_tokens = gate._capture_expert_sel_count.item()
            if n_tokens > 0:
                n_exp = gate._capture_expert_sel_freq.shape[0]
                freq_buf = torch.empty(n_exp, dtype=torch.float32, pin_memory=True)
                wfreq_buf = torch.empty(n_exp, dtype=torch.float32, pin_memory=True)
                freq_buf.copy_(gate._capture_expert_sel_freq, non_blocking=True)
                wfreq_buf.copy_(gate._capture_expert_sel_wfreq, non_blocking=True)
                expert_sel[i] = {"freq": freq_buf, "weighted_freq": wfreq_buf, "token_count": n_tokens}

    # Synchronize — all copies complete
    torch.cuda.synchronize()

    # Zero all buffers (async on compute stream)
    for layer in layers:
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is not None and hasattr(gate, "_routing_accum"):
            gate._routing_accum.zero_()
            gate._routing_count.zero_()
            if hasattr(gate, "_routing_prefill_count"):
                gate._routing_prefill_count.zero_()
            gate._routing_topk_accum.zero_()
            gate._routing_max.fill_(float("-inf"))
        if gate is not None and hasattr(gate, "_capture_expert_sel_freq"):
            gate._capture_expert_sel_freq.zero_()
            gate._capture_expert_sel_wfreq.zero_()
            gate._capture_expert_sel_count.zero_()
        if hasattr(layer, "_residual_accum"):
            layer._residual_accum.zero_()
            layer._residual_count.zero_()
        if hasattr(layer, "_capture_pre_moe_accum"):
            layer._capture_pre_moe_accum.zero_()
            layer._capture_pre_moe_count.zero_()
        if hasattr(layer, "_capture_pre_attn_accum"):
            layer._capture_pre_attn_accum.zero_()
            layer._capture_pre_attn_count.zero_()
        if hasattr(layer, "_residual_stream_buf"):
            layer._residual_stream_buf.zero_()
        attn = getattr(layer, "self_attn", getattr(layer, "attn", None))
        if attn is not None and hasattr(attn, "_mla_accum"):
            attn._mla_accum.zero_()
            if hasattr(attn, "_mla_count"):
                attn._mla_count.zero_()
        if attn is not None and hasattr(attn, "_head_norms"):
            attn._head_norms.zero_()
            attn._head_count.zero_()
            attn._head_max.zero_()
        if hasattr(layer, "_dla_scores"):
            layer._dla_scores.zero_()

    # Assemble payload
    payload: dict[str, Any] = {
        "schema_version": 6,
        "request_id": request_id,
        "input_len": input_len,
        "flush_idx": _flush_count,
        "timestamp": time.time(),
        "prompt_hash": hashlib.sha256(prompt_text.encode()).hexdigest(),
        "prompt_text": prompt_text,
        "contaminated": contaminated,
        "routing_mean": routing_mean.clone(),
        "routing_topk_freq": routing_topk_freq.clone(),
        "routing_max": routing_max.clone(),
        "residual_mean": residual_mean.clone(),
    }
    if mla_mean is not None:
        payload["mla_mean"] = mla_mean.clone()
    if has_pre_moe:
        payload["pre_moe_mean"] = pre_moe_mean.clone()
    if has_pre_attn:
        payload["pre_attn_mean"] = pre_attn_mean.clone()
    if dla_scores is not None:
        payload["dla_scores"] = dla_scores.clone()
    if residual_stream:
        payload["residual_stream"] = {k: v.clone() for k, v in residual_stream.items()}
    if head_norms:
        payload["head_norms"] = {k: v.clone() for k, v in head_norms.items()}
        payload["head_max"] = {k: v.clone() for k, v in head_max.items()}
    if expert_sel:
        payload["expert_sel"] = {
            k: {"freq": v["freq"].clone(), "weighted_freq": v["weighted_freq"].clone(), "token_count": v["token_count"]}
            for k, v in expert_sel.items()
        }

    try:
        _write_queue.put_nowait(payload)
    except queue.Full:
        logger.warning("[capture] Write queue full, dropping request %s", request_id)


def _disk_writer_loop(output_dir: Path) -> None:
    """Background thread: dequeue captured data and write to NVMe."""
    while True:
        try:
            item = _write_queue.get(timeout=5.0)
        except queue.Empty:
            continue
        if item is None:
            break
        flush_idx = item["flush_idx"]
        rid = item["request_id"]
        out_path = output_dir / f"{flush_idx:06d}_{rid}.pt"
        try:
            torch.save(item, out_path)
        except Exception as e:
            logger.error("[capture] Failed to write %s: %s", out_path, e)
        _write_queue.task_done()


def shutdown() -> None:
    """Signal the writer thread to exit and wait for pending writes."""
    _write_queue.put(None)
    if _writer_thread is not None:
        _writer_thread.join(timeout=30.0)
    logger.info("[capture] Shutdown complete. %d flushes total.", _flush_count)


def get_status() -> dict[str, Any]:
    """Return current capture system status."""
    return {
        "initialized": _model is not None,
        "flush_count": _flush_count,
        "queue_size": _write_queue.qsize(),
        "output_dir": str(_output_dir),
        "num_layers": _num_layers,
    }

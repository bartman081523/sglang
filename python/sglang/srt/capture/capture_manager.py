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

    is_parallel = _detect_parallel(layers)

    # BUG-147: under the overlap scheduler the next batch, which may still contain this
    # request, is already enqueued on another stream; wait for it before gathering or zeroing.
    _device_sync()

    if is_parallel:
        _flush_parallel(request_id, input_len, req_pool_idx, layers, prompt_text=prompt_text)
    else:
        _flush_legacy(request_id, input_len, layers, prompt_text=prompt_text)


def _detect_parallel(layers: list) -> bool:
    """Parallel mode iff any per-layer accumulator is 2D [max_slots, dim]."""
    for layer in layers:
        for mod, name in (
            (_gate_of(layer), "_routing_accum"),
            (layer, "_residual_accum"),
            (layer, "_capture_pre_attn_accum"),
            (layer, "_capture_pre_moe_accum"),
        ):
            buf = getattr(mod, name, None) if mod is not None else None
            if isinstance(buf, torch.Tensor):
                return buf.dim() == 2
    return False


def _skip_snapshot() -> dict[str, int]:
    """Cumulative hook skip/pad counters of this process (rank 0), see cuda_graph_capture."""
    from sglang.srt.capture import cuda_graph_capture

    snap = dict(cuda_graph_capture.skip_counts)
    if snap and _flush_count % 100 == 1:
        logger.warning("[capture] hook skip counters: %s", snap)
    return snap


def _host_empty(shape, dtype=torch.float32) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, pin_memory=torch.cuda.is_available())


def _device_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _is_writer_rank() -> bool:
    """Only global rank 0 writes files; TP ranks hold replicated data for the same requests."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True


class _SlotReader:
    """Collects one slot row from many per-layer GPU buffers.

    Rows are gathered with one stack kernel per buffer kind and copied into
    pinned host memory asynchronously. Nothing on the host may be read until
    ``finish()`` has synchronized (the pre-fix code divided pinned buffers
    while the async D2H copy was still in flight).
    """

    def __init__(self, slot: int):
        self.slot = slot
        self._pending: list[tuple[str, list[int], torch.Tensor]] = []
        self._zero: list[torch.Tensor] = []
        self.host: dict[str, tuple[list[int], torch.Tensor]] = {}

    def add(self, key: str, items: list[tuple[int, torch.Tensor]], zero: bool = True) -> None:
        if not items:
            return
        layer_ids = [i for i, _ in items]
        rows = [buf[self.slot] for _, buf in items]
        stacked = torch.stack(rows)
        host = _host_empty(tuple(stacked.shape), stacked.dtype)
        host.copy_(stacked, non_blocking=True)
        self._pending.append((key, layer_ids, host))
        if zero:
            self._zero.extend(rows)

    def finish(self) -> None:
        # Zeroing is enqueued after the copies on the same stream, so it cannot
        # clobber them; the sync also orders it before the next forward, which
        # may run on a different stream and reuse this slot.
        if self._zero:
            torch._foreach_zero_(self._zero)
        _device_sync()
        for key, layer_ids, host in self._pending:
            self.host[key] = (layer_ids, host)

    def mean(self, key: str, num_layers: int, dim: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Per-layer mean [num_layers, dim] and token counts [num_layers] (0 = no data)."""
        if key not in self.host:
            return None
        layer_ids, sums = self.host[key]
        _, counts = self.host[key + ".count"]
        counts = counts.reshape(-1).to(torch.int64)
        out = torch.zeros(num_layers, dim, dtype=torch.float32)
        cnt = torch.zeros(num_layers, dtype=torch.int64)
        for j, i in enumerate(layer_ids):
            cnt[i] = counts[j]
            if counts[j] > 0:
                out[i] = sums[j].to(torch.float32) / counts[j].item()
        return out, cnt

    def raw(self, key: str, num_layers: int, dim: int) -> torch.Tensor | None:
        if key not in self.host:
            return None
        layer_ids, rows = self.host[key]
        out = torch.zeros(num_layers, dim, dtype=torch.float32)
        for j, i in enumerate(layer_ids):
            out[i] = rows[j].to(torch.float32)
        return out


def _gate_of(layer):
    return getattr(getattr(layer, "mlp", None), "gate", None)


def _attn_of(layer):
    return getattr(layer, "self_attn", getattr(layer, "attn", None))


def _collect_parallel(reader: _SlotReader, layers: list) -> None:
    """Register every 2D (parallel-mode) capture buffer present on the model."""
    def items(get, name):
        out = []
        for i, layer in enumerate(layers):
            mod = get(layer)
            buf = getattr(mod, name, None) if mod is not None else None
            if isinstance(buf, torch.Tensor) and buf.dim() == 2:
                out.append((i, buf))
        return out

    self_ = lambda layer: layer  # noqa: E731
    kinds = [
        ("routing", _gate_of, "_routing_accum", "_routing_count"),
        ("expert_sel_freq", _gate_of, "_capture_expert_sel_freq", "_capture_expert_sel_count"),
        ("residual", self_, "_residual_accum", "_residual_count"),
        ("pre_moe", self_, "_capture_pre_moe_accum", "_capture_pre_moe_count"),
        ("pre_attn", self_, "_capture_pre_attn_accum", "_capture_pre_attn_count"),
        ("mla", _attn_of, "_mla_accum", "_mla_count"),
        ("head_norms", _attn_of, "_head_norms", "_head_count"),
    ]
    for key, get, accum_name, count_name in kinds:
        reader.add(key, items(get, accum_name))
        reader.add(key + ".count", items(get, count_name))
    reader.add("routing_topk", items(_gate_of, "_routing_topk_accum"))
    reader.add("expert_sel_wfreq", items(_gate_of, "_capture_expert_sel_wfreq"))
    reader.add("dla", items(self_, "_dla_scores"))
    # Global (not per-slot) in parallel mode; reset here so it cannot grow unbounded.
    for i, layer in enumerate(layers):
        gate = _gate_of(layer)
        if gate is not None and isinstance(getattr(gate, "_routing_max", None), torch.Tensor) \
                and gate._routing_max.dim() == 2:
            reader._zero.append(gate._routing_max[reader.slot])


def _flush_parallel(
    request_id: str,
    input_len: int,
    req_pool_idx: int | None,
    layers: list,
    *,
    prompt_text: str = "",
) -> None:
    """Parallel-mode flush: read one slot, compute means, zero the slot."""
    if req_pool_idx is None:
        logger.warning("[capture] Parallel flush called without req_pool_idx, skipping %s", request_id)
        return

    reader = _SlotReader(req_pool_idx)
    _collect_parallel(reader, layers)
    reader.finish()  # single device sync for the whole flush

    if not _is_writer_rank():
        return

    L = _num_layers
    token_counts: dict[str, torch.Tensor] = {}
    payload: dict[str, Any] = {
        "schema_version": 7,
        "request_id": request_id,
        "input_len": input_len,
        "flush_idx": _flush_count,
        "timestamp": time.time(),
        "req_pool_idx": req_pool_idx,
        "prompt_hash": hashlib.sha256(prompt_text.encode()).hexdigest(),
        "prompt_text": prompt_text,
    }

    def put_mean(key: str, out_key: str, dim: int, required: bool = False) -> None:
        res = reader.mean(key, L, dim)
        if res is None:
            if required:
                payload[out_key] = torch.zeros(L, dim)
            return
        payload[out_key], token_counts[out_key] = res

    put_mean("routing", "routing_mean", _n_experts, required=True)
    topk = reader.raw("routing_topk", L, _n_experts)
    payload["routing_topk_freq"] = topk if topk is not None else torch.zeros(L, _n_experts)
    put_mean("residual", "residual_mean", _hidden_size, required=True)
    if _kv_rank > 0:
        put_mean("mla", "mla_mean", _kv_rank, required=True)
    put_mean("pre_moe", "pre_moe_mean", _hidden_size)
    put_mean("pre_attn", "pre_attn_mean", _hidden_size)

    if "dla" in reader.host:
        dim = reader.host["dla"][1].shape[-1]
        payload["dla_scores"] = reader.raw("dla", L, dim)

    if "head_norms" in reader.host:
        layer_ids, sums = reader.host["head_norms"]
        _, counts = reader.host["head_norms.count"]
        counts = counts.reshape(-1)
        payload["head_norms"] = {
            i: (sums[j] / counts[j].item()) if counts[j] > 0 else torch.zeros_like(sums[j])
            for j, i in enumerate(layer_ids)
        }
        token_counts["head_norms"] = torch.tensor([int(c) for c in counts])

    if "expert_sel_freq" in reader.host:
        layer_ids, freq = reader.host["expert_sel_freq"]
        _, wfreq = reader.host["expert_sel_wfreq"]
        _, counts = reader.host["expert_sel_freq.count"]
        counts = counts.reshape(-1)
        expert_sel = {
            i: {"freq": freq[j].clone(), "weighted_freq": wfreq[j].clone(), "token_count": int(counts[j])}
            for j, i in enumerate(layer_ids)
            if counts[j] > 0
        }
        if expert_sel:
            payload["expert_sel"] = expert_sel

    # schema 7: per-hook, per-layer token counts (prompt tokens actually
    # prefilled + decode steps), for checking coverage against input_len.
    payload["token_counts"] = token_counts
    payload["capture_skips"] = _skip_snapshot()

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
    routing_mean = torch.zeros(_num_layers, _n_experts, dtype=torch.float32, pin_memory=torch.cuda.is_available())
    routing_topk_freq = torch.zeros(_num_layers, _n_experts, dtype=torch.float32, pin_memory=torch.cuda.is_available())
    routing_max = torch.zeros(_num_layers, _n_experts, dtype=torch.float32, pin_memory=torch.cuda.is_available())
    residual_mean = torch.zeros(_num_layers, _hidden_size, dtype=torch.float32, pin_memory=torch.cuda.is_available())
    if _kv_rank > 0:
        mla_mean = torch.zeros(_num_layers, _kv_rank, dtype=torch.float32, pin_memory=torch.cuda.is_available())
    else:
        mla_mean = None
    pre_moe_mean = torch.zeros(_num_layers, _hidden_size, dtype=torch.float32, pin_memory=torch.cuda.is_available())
    has_pre_moe = False
    pre_attn_mean = torch.zeros(_num_layers, _hidden_size, dtype=torch.float32, pin_memory=torch.cuda.is_available())
    has_pre_attn = False
    dla_scores = None
    mla_counts: dict[int, int] = {}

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
            mla_counts[i] = count
            if count > 0:
                mla_mean[i].copy_(attn._mla_accum, non_blocking=True)
            else:
                mla_mean[i].zero_()

        if hasattr(layer, "_dla_scores"):
            if dla_scores is None:
                n_targets = layer._dla_scores.shape[0]
                dla_scores = torch.empty(
                    _num_layers, n_targets, dtype=torch.float32, pin_memory=torch.cuda.is_available()
                )
            dla_scores[i].copy_(layer._dla_scores, non_blocking=True)

    # capture_layer_output streaming (selected layers)
    residual_stream: dict[int, torch.Tensor] = {}
    n_prefill = min(input_len, 8192)
    for layer_idx in _residual_stream_layers:
        if layer_idx < len(layers) and hasattr(layers[layer_idx], "_residual_stream_buf"):
            buf = torch.empty(n_prefill, _hidden_size, dtype=torch.bfloat16, pin_memory=torch.cuda.is_available())
            buf.copy_(layers[layer_idx]._residual_stream_buf[:n_prefill], non_blocking=True)
            residual_stream[layer_idx] = buf

    # capture_head_norms (selected layers)
    head_norms: dict[int, torch.Tensor] = {}
    head_max: dict[int, torch.Tensor] = {}
    for i, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", getattr(layer, "attn", None))
        if attn is not None and hasattr(attn, "_head_norms"):
            n_heads = attn._head_norms.shape[0]
            norms_buf = torch.empty(n_heads, dtype=torch.float32, pin_memory=torch.cuda.is_available())
            max_buf = torch.empty(n_heads, dtype=torch.float32, pin_memory=torch.cuda.is_available())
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
                freq_buf = torch.empty(n_exp, dtype=torch.float32, pin_memory=torch.cuda.is_available())
                wfreq_buf = torch.empty(n_exp, dtype=torch.float32, pin_memory=torch.cuda.is_available())
                freq_buf.copy_(gate._capture_expert_sel_freq, non_blocking=True)
                wfreq_buf.copy_(gate._capture_expert_sel_wfreq, non_blocking=True)
                expert_sel[i] = {"freq": freq_buf, "weighted_freq": wfreq_buf, "token_count": n_tokens}

    # Synchronize — all copies complete. Host buffers are only touched after this.
    _device_sync()
    if mla_mean is not None:
        for i, count in mla_counts.items():
            mla_mean[i].div_(count)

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
    # Order the zeroing before the next forward, which may run on another stream.
    _device_sync()

    if not _is_writer_rank():
        return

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
        "capture_skips": _skip_snapshot(),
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

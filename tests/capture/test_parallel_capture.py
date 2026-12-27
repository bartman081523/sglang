"""Parallel (Mode 3) capture must attribute every token row to its own request.

Tests:
- extend batches carry one req_pool_index per request, not per token; hooks
  must use capture_slots() and capture prefill tokens (previously dropped);
- batched (concurrent) capture must equal one-request-at-a-time capture;
- eager chunks larger than the scratch buffers are captured, not skipped;
- misaligned rows are skipped, never misattributed;
- parallel flush returns means (not sums) and zeroes only the flushed slot.
"""

import json
import sys
import types
from enum import IntEnum
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from conftest import _load_capture_module, _make_mock_model


class _Mode(IntEnum):
    EXTEND = 1
    DECODE = 2
    MIXED = 3
    TARGET_VERIFY = 4

    def is_extend_or_draft_extend_or_mixed(self):
        return self in (_Mode.EXTEND, _Mode.MIXED)


def _fb(mode, rpi, lens=None):
    fb = types.SimpleNamespace(forward_mode=mode, req_pool_indices=torch.tensor(rpi, dtype=torch.int64))
    if lens is not None:
        fb.extend_seq_lens = torch.tensor(lens, dtype=torch.int32)
        fb.extend_num_tokens = int(sum(lens))
    else:
        fb.extend_seq_lens = None
        fb.extend_num_tokens = None
    return fb


def _modules():
    _load_capture_module("config.py")
    _load_capture_module("intervention.py")
    runtime_ctx = MagicMock()
    runtime_ctx.get_parallel = MagicMock(return_value=types.SimpleNamespace(attn_tp_size=1, attn_dp_size=1))
    sys.modules.setdefault("sglang.srt.runtime_context", runtime_ctx)
    if "sglang.srt.layers" not in sys.modules:
        pkg = types.ModuleType("sglang.srt.layers")
        pkg.__path__ = []
        sys.modules["sglang.srt.layers"] = pkg
    br = _load_capture_module("buffer_registry.py")
    cgc = _load_capture_module("cuda_graph_capture.py")
    cm = _load_capture_module("capture_manager.py")
    cfgmod = _load_capture_module("config.py")
    return br, cgc, cm, cfgmod


HIDDEN, EXPERTS, KV, TOPK = 16, 8, 4, 2


def _small_config():
    return types.SimpleNamespace(
        hidden_size=HIDDEN, n_routed_experts=EXPERTS, kv_lora_rank=KV,
        num_experts_per_tok=TOPK, num_hidden_layers=2, n_shared_experts=0,
        num_attention_heads=4, head_dim=8,
    )


def _build(tmp_path, *, max_batch_size, parallel=True, slots=8):
    br, cgc, cm, _ = _modules()
    model = _make_mock_model(_small_config(), n_layers=2)
    cfg = {
        "enabled": True, "parallel_capture": parallel, "max_slots": slots,
        "max_batch_size": max_batch_size, "capture_routing": True,
        "capture_residual": True, "capture_mla_latent": True,
        "capture_pre_attn": True, "capture_pre_moe": True,
        "capture_expert_selection": True, "residual_stream_layers": [],
        "output_dir": str(tmp_path / "out"),
    }
    path = tmp_path / "capture_control.json"
    path.write_text(json.dumps(cfg))
    out = br.register_capture_buffers(model, control_path=path, max_running_requests=slots)
    assert out is not None
    cm.init_flush_system(model, out)
    cm._write_queue = _Sink()  # writer threads (any test) now just see an empty queue
    return model, cgc, cm


class _Sink:
    """Stand-in for the writer queue: records payloads instead of writing files."""

    def __init__(self):
        self.items = []

    def put_nowait(self, item):
        self.items.append(item)

    def get(self, timeout=None):
        import queue
        import time
        time.sleep(min(timeout or 0.1, 0.1))
        raise queue.Empty

    def qsize(self):
        return len(self.items)


def _run_hooks(model, cgc, fb, hs, logits, latent, topk_ids, topk_w):
    """Run every hook on every layer for one forward, as the model files do."""
    slots = cgc.capture_slots(fb)
    for layer in model.model.layers:
        gate = layer.mlp.gate
        cgc.capture_pre_attn(layer, hs, slots)
        cgc.capture_mla_latent(layer.self_attn, latent)
        cgc.accumulate_mla_snapshot(layer.self_attn, slots)
        cgc.capture_pre_moe(layer, hs, slots)
        cgc.capture_routing(gate, logits, slots)
        cgc.capture_expert_selection(gate, topk_ids, topk_w, slots)
        cgc.capture_residual(layer, hs, slots)


def _tokens(gen, n):
    hs = torch.randn(n, HIDDEN, generator=gen)
    logits = torch.randn(n, EXPERTS, generator=gen)
    latent = torch.randn(n, KV, generator=gen)
    topk_ids = torch.stack([torch.randperm(EXPERTS, generator=gen)[:TOPK] for _ in range(n)])
    topk_w = torch.rand(n, TOPK, generator=gen)
    return hs, logits, latent, topk_ids, topk_w


def _flush_all(cm, slots):
    out = {}
    for s in slots:
        cm.flush_capture_buffers(f"r{s}", 0, req_pool_idx=s, prompt_text="")
        out[s] = cm._write_queue.items.pop()
    return out


def _make_requests(seed, prompt_lens, decode_steps):
    gen = torch.Generator().manual_seed(seed)
    return {
        slot: {"prefill": _tokens(gen, plen), "decode": [_tokens(gen, 1) for _ in range(decode_steps)]}
        for slot, plen in prompt_lens.items()
    }


def _serial(model, cgc, cm, reqs):
    for slot, r in reqs.items():
        plen = r["prefill"][0].shape[0]
        _run_hooks(model, cgc, _fb(_Mode.EXTEND, [slot], [plen]), *r["prefill"])
        for step in r["decode"]:
            _run_hooks(model, cgc, _fb(_Mode.DECODE, [slot]), *step)
    return _flush_all(cm, list(reqs))


def _batched(model, cgc, cm, reqs):
    slots = list(reqs)
    lens = [reqs[s]["prefill"][0].shape[0] for s in slots]
    cat = [torch.cat([reqs[s]["prefill"][k] for s in slots]) for k in range(5)]
    _run_hooks(model, cgc, _fb(_Mode.EXTEND, slots, lens), *cat)
    for t in range(len(reqs[slots[0]]["decode"])):
        step = [torch.cat([reqs[s]["decode"][t][k] for s in slots]) for k in range(5)]
        _run_hooks(model, cgc, _fb(_Mode.DECODE, slots), *step)
    return _flush_all(cm, slots)


_COMPARED = ["routing_mean", "routing_topk_freq", "residual_mean", "mla_mean", "pre_moe_mean", "pre_attn_mean"]


@pytest.mark.parametrize("max_batch_size", [64, 4])  # 4 forces the eager (allocating) fallback for prefill
def test_batched_capture_matches_serial(tmp_path, max_batch_size):
    reqs = _make_requests(0, {1: 7, 2: 3, 5: 11}, decode_steps=4)
    model, cgc, cm = _build(tmp_path, max_batch_size=max_batch_size)
    ser = _serial(model, cgc, cm, reqs)
    model, cgc, cm = _build(tmp_path, max_batch_size=max_batch_size)
    bat = _batched(model, cgc, cm, reqs)
    for s in reqs:
        for key in _COMPARED:
            torch.testing.assert_close(bat[s][key], ser[s][key], rtol=1e-5, atol=1e-5, msg=key)
        for i in (0, 1):
            torch.testing.assert_close(bat[s]["expert_sel"][i]["freq"], ser[s]["expert_sel"][i]["freq"])


def test_parallel_capture_covers_prefill_tokens(tmp_path):
    reqs = _make_requests(1, {1: 9, 3: 5}, decode_steps=2)
    model, cgc, cm = _build(tmp_path, max_batch_size=4)
    out = _batched(model, cgc, cm, reqs)
    for s, plen in ((1, 9), (3, 5)):
        expected = plen + 2
        for key in ("routing_mean", "residual_mean", "pre_attn_mean", "pre_moe_mean", "mla_mean"):
            assert out[s]["token_counts"][key].tolist() == [expected, expected], key
        assert out[s]["expert_sel"][0]["token_count"] == expected
        assert "capture_skips" in out[s]
        # Mean (not sum) of exactly this request's tokens.
        hs = torch.cat([reqs[s]["prefill"][0]] + [d[0] for d in reqs[s]["decode"]])
        torch.testing.assert_close(out[s]["residual_mean"][0], hs.mean(0), rtol=1e-5, atol=1e-5)
        lat = torch.cat([reqs[s]["prefill"][2]] + [d[2] for d in reqs[s]["decode"]])
        torch.testing.assert_close(out[s]["mla_mean"][1], lat.mean(0), rtol=1e-5, atol=1e-5)


def test_flush_zeroes_only_its_slot(tmp_path):
    reqs = _make_requests(2, {1: 4, 2: 4}, decode_steps=1)
    model, cgc, cm = _build(tmp_path, max_batch_size=64)
    slots = [1, 2]
    cat = [torch.cat([reqs[s]["prefill"][k] for s in slots]) for k in range(5)]
    _run_hooks(model, cgc, _fb(_Mode.EXTEND, slots, [4, 4]), *cat)
    _flush_all(cm, [1])
    layer = model.model.layers[0]
    assert layer._residual_count[1].item() == 0
    assert layer._residual_accum[1].abs().sum().item() == 0
    assert layer._residual_count[2].item() == 4


def test_misaligned_rows_are_skipped_not_misattributed(tmp_path):
    model, cgc, cm = _build(tmp_path, max_batch_size=64)
    layer = model.model.layers[0]
    # 2 token rows but 4 request slots (e.g. scattered input): old code used rpi[:2].
    before = cgc.skip_counts.get("capture_residual:fewer_rows", 0)
    cgc.capture_residual(layer, torch.ones(2, HIDDEN), torch.tensor([1, 2, 3, 4]))
    assert layer._residual_count.sum().item() == 0
    assert cgc.skip_counts["capture_residual:fewer_rows"] == before + 1  # skips are counted, not silent


def test_capture_slots_modes():
    _, cgc, _, _ = _modules()
    fb = _fb(_Mode.EXTEND, [3, 5], [2, 3])
    assert cgc.capture_slots(fb).tolist() == [3, 3, 5, 5, 5]
    assert cgc.capture_slots(fb) is cgc.capture_slots(fb)  # computed once per forward
    assert cgc.capture_slots(_fb(_Mode.MIXED, [3, 5], [4, 1])).tolist() == [3, 3, 3, 3, 5]
    dec = _fb(_Mode.DECODE, [3, 5])
    assert cgc.capture_slots(dec) is dec.req_pool_indices
    assert cgc.capture_slots(None) is None


def test_trailing_padding_rows_go_to_slot_zero(tmp_path):
    model, cgc, cm = _build(tmp_path, max_batch_size=64)
    layer = model.model.layers[0]
    cgc.capture_residual(layer, torch.ones(4, HIDDEN), torch.tensor([2, 2, 2]))
    assert layer._residual_count[2].item() == 3
    assert layer._residual_count[0].item() == 1


def test_legacy_mode_unchanged_for_large_prefill(tmp_path):
    """Legacy Welford mean (one sample per forward) also covers chunks larger than scratch."""
    model, cgc, cm = _build(tmp_path, max_batch_size=2, parallel=False)
    layer = model.model.layers[0]
    hs = torch.randn(6, HIDDEN)
    cgc.capture_residual(layer, hs, None)
    assert layer._residual_count.item() == 1
    torch.testing.assert_close(layer._residual_accum, hs.mean(0))


def test_runtime_validation():
    _, _, _, cfgmod = _modules()
    ok = dict(prefill_graph_backend="disabled", attn_dp_size=1, input_scattered=False,
              disable_radix_cache=True, max_running_requests=32)
    assert cfgmod.validate_capture_runtime({"parallel_capture": True}, **ok) == []
    with pytest.raises(cfgmod.CaptureConfigError, match="cuda-graph-backend-prefill"):
        cfgmod.validate_capture_runtime({"parallel_capture": True}, **{**ok, "prefill_graph_backend": "breakable"})
    with pytest.raises(cfgmod.CaptureConfigError, match="attn_dp_size"):
        cfgmod.validate_capture_runtime({"parallel_capture": True}, **{**ok, "attn_dp_size": 2})
    with pytest.raises(cfgmod.CaptureConfigError, match="Legacy"):
        cfgmod.validate_capture_runtime({"parallel_capture": False}, **ok)
    warns = cfgmod.validate_capture_runtime({"parallel_capture": True}, **{**ok, "disable_radix_cache": False})
    assert any("radix" in w for w in warns)


def test_control_path_env_override(monkeypatch, tmp_path):
    _, _, _, cfgmod = _modules()
    monkeypatch.delenv(cfgmod.CAPTURE_CONTROL_ENV, raising=False)
    assert cfgmod.capture_control_path() == Path("/tmp/capture_control.json")
    monkeypatch.setenv(cfgmod.CAPTURE_CONTROL_ENV, str(tmp_path / "c.json"))
    monkeypatch.setenv(cfgmod.INTERVENTION_CONTROL_ENV, str(tmp_path / "i.json"))
    assert cfgmod.capture_control_path() == tmp_path / "c.json"
    assert cfgmod.intervention_control_path() == tmp_path / "i.json"


def test_expert_selection_accepts_any_topk_output(tmp_path):
    """Packed outputs (no to_standard) must be captured; id-less outputs skipped and counted."""
    from collections import namedtuple

    model, cgc, cm = _build(tmp_path, max_batch_size=64)
    gate = model.model.layers[0].mlp.gate
    Packed = namedtuple("StandardTopKOutputPacked", "topk_weights topk_ids router_logits packed_topk_ids")
    ids = torch.tensor([[0, 1], [2, 3]])
    out = Packed(torch.ones(2, 2), ids, torch.zeros(2, EXPERTS), ids)
    cgc.capture_expert_selection_from(gate, out, torch.tensor([4, 4]), layer_id=0)
    assert gate._capture_expert_sel_count[4].item() == 2
    assert gate._capture_expert_sel_freq[4, :4].tolist() == [1, 1, 1, 1]
    Ragged = namedtuple("TritonKernelTopKOutput", "gather_indx scatter_indx")
    before = cgc.skip_counts.get("capture_expert_selection:no_topk_ids", 0)
    cgc.capture_expert_selection_from(gate, Ragged(None, None), torch.tensor([4, 4]), layer_id=0)
    assert cgc.skip_counts["capture_expert_selection:no_topk_ids"] == before + 1

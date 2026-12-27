"""Capture regressions (BUG-145, BUG-147, BUG-144, scratch sizing).
BUG-151 (intervention fallback) is covered in test_intervention_fallback.py.

Every case except test_unregistered_hooks_count_nothing is a regression test; that one guards against
over-counting.
"""

import ast
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import torch

from test_parallel_capture import _build, _modules, HIDDEN, EXPERTS, TOPK
from conftest import _load_capture_module

_SRT = Path(__file__).resolve().parents[2] / "python" / "sglang" / "srt"


def _parallel_ctx():
    return sys.modules["sglang.srt.runtime_context"].get_parallel


# --- BUG-145: routing reaches the gate on every GPU forward path --------------------


def _class_methods(tree, cls_name):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            return {f.name: f for f in node.body if isinstance(f, ast.FunctionDef)}
    raise AssertionError(f"class {cls_name} not found")


def _gate_calls(fn, attr="gate"):
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == attr
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "self"
        ):
            yield node


def test_every_gpu_gate_call_passes_forward_batch():
    """Mode 3 routing was all-zero because the MoE forward paths called the gate without
    forward_batch, so the routing hook had no slots and returned (BUG-145). forward_cpu is CPU-only."""
    tree = ast.parse((_SRT / "models" / "deepseek_v2.py").read_text())
    methods = _class_methods(tree, "DeepseekV2MoE")
    checked = 0
    # Upstream moved forward_normal's gate call into gate_and_topk; its call site must pass forward_batch too.
    names = ("forward_normal", "forward_normal_dual_stream", "forward_deepep", "op_gate", "gate_and_topk")
    for name in names:
        if name not in methods:
            continue
        for call in _gate_calls(methods[name]):
            checked += 1
            assert any(k.arg == "forward_batch" for k in call.keywords), f"{name}: self.gate() without forward_batch"
    if "gate_and_topk" in methods:
        routed = [c for n in names if n in methods for c in _gate_calls(methods[n], attr="gate_and_topk")]
        assert routed, "no self.gate_and_topk() call found"
        for call in routed:
            assert any(k.arg == "forward_batch" for k in call.keywords), "self.gate_and_topk() without forward_batch"
    assert checked >= 4


def test_moe_gate_captures_routing_before_every_logits_return():
    """MoEGate.forward has early returns (fp32 router, deterministic mode); each must reach the
    routing hook, or those configs capture all-zero routing. The AMX branch is CPU-only."""
    tree = ast.parse((_SRT / "models" / "deepseek_v2.py").read_text())
    fwd = _class_methods(tree, "MoEGate")["forward"]

    def is_capture(stmt):
        return (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and stmt.value.func.attr == "_capture_routing"
        )

    def walk(body, in_amx, captured):
        for stmt in body:
            if is_capture(stmt):
                captured = True
            if isinstance(stmt, ast.Return) and not in_amx:
                assert captured, f"return at line {stmt.lineno} skips routing capture"
            if isinstance(stmt, ast.If):
                amx = in_amx or "use_intel_amx_backend" in ast.unparse(stmt.test)
                walk(stmt.body, amx, captured)
                walk(stmt.orelse, in_amx, captured)

    walk(fwd.body, False, False)


# --- no hook early return goes uncounted --------------------------------------------------


class _Owed:
    """Stand-in for upstream's deferred OwedOutput handle (not a tensor)."""


@pytest.mark.parametrize(
    "hook, call",
    [
        ("capture_routing:no_batch", lambda cgc, L: cgc.capture_routing(L.mlp.gate, torch.zeros(2, EXPERTS), None)),
        ("capture_pre_attn:no_batch", lambda cgc, L: cgc.capture_pre_attn(L, torch.zeros(2, HIDDEN), None)),
        ("capture_pre_moe:no_batch", lambda cgc, L: cgc.capture_pre_moe(L, torch.zeros(2, HIDDEN), None)),
        ("capture_residual:not_tensor", lambda cgc, L: cgc.capture_residual(L, _Owed(), torch.tensor([1, 1]))),
        ("capture_pre_attn:not_tensor", lambda cgc, L: cgc.capture_pre_attn(L, _Owed(), torch.tensor([1, 1]))),
        ("capture_expert_selection:no_batch",
         lambda cgc, L: cgc.capture_expert_selection(L.mlp.gate, torch.zeros(2, TOPK, dtype=torch.int64),
                                                     torch.zeros(2, TOPK), None)),
        ("accumulate_mla_snapshot:no_batch", lambda cgc, L: cgc.accumulate_mla_snapshot(L.self_attn, None)),
    ],
)
def test_silent_hook_returns_are_counted(tmp_path, hook, call):
    """Hooks used to return without a trace (no batch context, OwedOutput input), so data loss
    showed up only as all-zero layers. Each such return must appear in capture_skips."""
    model, cgc, _ = _build(tmp_path, max_batch_size=8)
    before = cgc.skip_counts.get(hook, 0)
    call(cgc, model.model.layers[0])
    assert cgc.skip_counts.get(hook, 0) == before + 1


def test_unregistered_hooks_count_nothing():
    """A hook whose buffers are not registered (capture off) is not a skip."""
    _, cgc, _, _ = _modules()
    before = dict(cgc.skip_counts)
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.gate = torch.nn.Module()
    cgc.capture_routing(layer.mlp.gate, _Owed(), None)
    cgc.capture_residual(layer, _Owed(), None)
    cgc.capture_pre_attn(layer, _Owed(), None)
    assert cgc.skip_counts == before


# --- BUG-147: flush waits for the in-flight batch before reading the slot ------------


@pytest.mark.parametrize("parallel", [True, False])
def test_flush_syncs_device_before_gather(tmp_path, monkeypatch, parallel):
    """Under the overlap scheduler the next batch (still holding the finished request) is already
    enqueued; gathering/zeroing before a device sync leaked its tokens into the slot's next owner."""
    model, cgc, cm = _build(tmp_path, max_batch_size=8, parallel=parallel)
    events = []
    monkeypatch.setattr(cm, "_device_sync", lambda: events.append("sync"))
    real_stack = cm.torch.stack

    def stack(*a, **k):
        events.append("gather")
        return real_stack(*a, **k)

    monkeypatch.setattr(cm.torch, "stack", stack)
    for name in ("_flush_parallel", "_flush_legacy"):
        real = getattr(cm, name)
        monkeypatch.setattr(cm, name, lambda *a, _r=real, _n=name, **k: (events.append(_n), _r(*a, **k)))
    cm.flush_capture_buffers("r1", 0, req_pool_idx=1, prompt_text="")
    flush = "_flush_parallel" if parallel else "_flush_legacy"
    assert flush in events
    assert events.index("sync") < events.index(flush)
    if "gather" in events:
        assert events.index("sync") < events.index("gather")


# --- BUG-144: radix-cache namespace follows the intervention config -----------------------


def test_intervention_extra_key():
    """Prompt KV cached under one intervention config was reused under another (profile 0 was
    not namespaced at all). The key must change with the config and stay stable without changes."""
    cfg = _load_capture_module("config.py")
    k = cfg.intervention_extra_key
    assert k(None, profile_idx=0, config_version="") is None
    assert k("lora", profile_idx=0, config_version="") == "lora"
    assert k(None, profile_idx=2, config_version="") == ":ipx2"
    a = k(None, profile_idx=0, config_version="aaaa")
    b = k(None, profile_idx=0, config_version="bbbb")
    assert a != b and a is not None
    assert k(None, profile_idx=1, config_version="aaaa") != k(None, profile_idx=2, config_version="aaaa")


def test_intervention_config_version_tracks_content(monkeypatch, tmp_path):
    """The version is a content hash: identical content gives identical keys on every TP rank,
    any edit gives a new one, and a missing file keeps the legacy (un-versioned) key."""
    cfg = _load_capture_module("config.py")
    path = tmp_path / "intervention_control.json"
    monkeypatch.setenv(cfg.INTERVENTION_CONTROL_ENV, str(path))
    assert cfg.intervention_config_version() == ""
    path.write_text(json.dumps({"enabled": True, "alpha": 1.0}))
    v1 = cfg.intervention_config_version()
    assert len(v1) == 16 and cfg.intervention_config_version() == v1
    path.write_text(json.dumps({"enabled": True, "alpha": 2.0}))
    v2 = cfg.intervention_config_version()
    assert v2 != v1
    path.write_text(json.dumps({"enabled": True, "alpha": 1.0}))
    assert cfg.intervention_config_version() == v1


def test_request_plumbing_carries_config_version():
    """The version must travel tokenizer -> scheduler -> Req; dropping it anywhere silently
    restores the un-versioned key (static check, the managers are not importable on CPU)."""
    tm = (_SRT / "managers" / "tokenizer_manager.py").read_text()
    sch = (_SRT / "managers" / "scheduler.py").read_text()
    # Req lives in managers/req.py since upstream split it out of schedule_batch.py.
    req_py = _SRT / "managers" / "req.py"
    sb = (req_py if req_py.exists() else _SRT / "managers" / "schedule_batch.py").read_text()
    io = (_SRT / "managers" / "io_struct.py").read_text()
    assert "intervention_config_version=_intervention_config_version()" in tm
    assert "intervention_config_version=recv_req.intervention_config_version" in sch
    assert "config_version=intervention_config_version" in sb
    assert 'intervention_config_version: str = ""' in io


# --- Scratch sizing: attention-TP size comes from the runtime parallel context --------------


def test_capture_scratch_rows_scale_with_attn_tp(tmp_path):
    """The attention-TP lookup imported a function that no longer exists and fell back to 1,
    so scratch was max_batch_size rows instead of max_batch_size * attn_tp (TP8: 256 vs 2048)."""
    get_parallel = _parallel_ctx()
    prev = get_parallel.return_value
    get_parallel.return_value = types.SimpleNamespace(attn_tp_size=4)
    try:
        model, _, _ = _build(tmp_path, max_batch_size=8)
    finally:
        get_parallel.return_value = prev
    assert model.model.layers[0]._capture_pre_attn_hs_f32.shape[0] == 32
    assert model.model.layers[0].mlp.gate._routing_logits_f32.shape[0] == 32

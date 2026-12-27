"""Gate-offset and logit-floor interventions must apply the request's own profile (BUG-186, U10).

Each profile's routing-logit offset and floor must equal what a single-profile server with
that profile as its only config would apply, bitwise.
"""

import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import torch

from conftest import _load_capture_module, _make_mock_model

_SRT = Path(__file__).resolve().parents[2] / "python" / "sglang" / "srt"
_LAYERS = [0, 1]


def _buffer_registry():
    """A private buffer_registry (other test modules replace it in sys.modules)."""
    dp_attn = MagicMock()
    dp_attn.get_attention_tp_size = MagicMock(return_value=1)
    sys.modules.setdefault("sglang.srt.layers.dp_attention", dp_attn)
    ctx = MagicMock()
    ctx.get_parallel = MagicMock(return_value=types.SimpleNamespace(attn_tp_size=1, attn_dp_size=1))
    # Same stub as test_intervention_init_fatal: setdefault keeps whichever module installs it first.
    ctx.get_exec = MagicMock(return_value=types.SimpleNamespace(graph=types.SimpleNamespace(cuda_graph_config=None)))
    sys.modules.setdefault("sglang.srt.runtime_context", ctx)
    if "sglang.srt.layers" not in sys.modules:
        pkg = types.ModuleType("sglang.srt.layers")
        pkg.__path__ = []
        sys.modules["sglang.srt.layers"] = pkg
    for dep in ("config.py", "intervention.py", "intervention_watcher.py"):
        _load_capture_module(dep)
    spec = importlib.util.spec_from_file_location("_bug186_buffer_registry", _SRT / "capture" / "buffer_registry.py")
    br = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(br)
    return br


def _artifacts(tmp_path, n_experts, seed):
    g = torch.Generator().manual_seed(seed)
    dirs = {f"layer_{i}": torch.randn(n_experts, generator=g) for i in _LAYERS}
    floors = {f"layer_{i}": torch.randn(n_experts, generator=g) for i in _LAYERS}
    dpath, fpath = tmp_path / f"gate_dirs_{seed}.pt", tmp_path / f"floors_{seed}.pt"
    torch.save(dirs, dpath)
    torch.save(floors, fpath)
    return dpath, fpath


def _profile(dpath, fpath, alpha, floor_on):
    return {
        "layers": _LAYERS,
        "gate_offset": {"enabled": True, "directions": [{"path": str(dpath), "alpha": alpha}]},
        "logit_floor": {"enabled": floor_on, "floor_values_path": str(fpath)},
    }


def _register(br, model, tmp_path, name, cfg):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"enabled": True, **cfg}))
    return br.register_intervention_buffers(model, control_path=path)


def test_per_profile_buffers_hold_each_profiles_values(tmp_path, deepseek_config):
    """Loading is per profile already; the defect is only in which slice the hooks read."""
    br = _buffer_registry()
    n = deepseek_config.n_routed_experts
    d1, f1 = _artifacts(tmp_path, n, seed=1)
    d2, f2 = _artifacts(tmp_path, n, seed=2)
    model = _make_mock_model(deepseek_config, n_layers=2)
    _register(br, model, tmp_path, "two", {"profiles": {
        "base": _profile(d1, f1, alpha=0.5, floor_on=False),
        "named": _profile(d2, f2, alpha=-1.25, floor_on=True),
    }})
    gate = model.model.layers[0].mlp.gate
    assert not torch.equal(gate._gate_offset_composite_p[0], gate._gate_offset_composite_p[1])
    assert torch.isneginf(gate._logit_floor_p[0]).all()
    assert torch.isfinite(gate._logit_floor_p[1]).all()


def _route(br, iv, model, tmp_path, name, cfg, profile_idx, logits):
    """Register ``cfg`` on ``model``, select ``profile_idx`` and run both router hooks on layer 0."""
    _register(br, model, tmp_path, name, cfg)
    iv.set_forward_profile(profile_idx)
    gate = model.model.layers[0].mlp.gate
    out = iv.apply_gate_offset(gate, logits.clone())
    return iv.apply_logit_floor(gate, out)


def test_each_profile_routes_like_its_own_single_profile_server(tmp_path, deepseek_config):
    br = _buffer_registry()
    iv = sys.modules["sglang.srt.capture.intervention"]
    n = deepseek_config.n_routed_experts
    d1, f1 = _artifacts(tmp_path, n, seed=1)
    d2, f2 = _artifacts(tmp_path, n, seed=2)
    base = _profile(d1, f1, alpha=0.5, floor_on=False)
    named = _profile(d2, f2, alpha=-1.25, floor_on=True)
    logits = torch.randn(5, n, generator=torch.Generator().manual_seed(7))

    # References first: registration replaces the module-level intervention state.
    want = [
        _route(br, iv, _make_mock_model(deepseek_config, n_layers=2), tmp_path, f"ref{p}", cfg, 0, logits)
        for p, cfg in enumerate((base, named))
    ]
    two = _make_mock_model(deepseek_config, n_layers=2)
    for p in (1, 0, 1):
        got = _route(br, iv, two, tmp_path, "two", {"profiles": {"base": base, "named": named}}, p, logits)
        assert torch.equal(got, want[p]), f"profile {p}"


def test_profiles_differing_only_in_floor_route_differently(tmp_path, deepseek_config):
    br = _buffer_registry()
    iv = sys.modules["sglang.srt.capture.intervention"]
    n = deepseek_config.n_routed_experts
    d1, f1 = _artifacts(tmp_path, n, seed=3)
    cfg = {"profiles": {"off": _profile(d1, f1, alpha=0.0, floor_on=False),
                        "on": _profile(d1, f1, alpha=0.0, floor_on=True)}}
    logits = torch.full((3, n), -1e4)
    model = _make_mock_model(deepseek_config, n_layers=2)
    off = _route(br, iv, model, tmp_path, "floor", cfg, 0, logits)
    on = _route(br, iv, model, tmp_path, "floor", cfg, 1, logits)
    assert torch.equal(off, logits)
    floor = model.model.layers[0].mlp.gate._logit_floor_p[1]
    assert torch.equal(on, torch.maximum(logits, floor.unsqueeze(0)))

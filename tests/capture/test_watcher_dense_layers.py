"""BUG-224: disabling interventions must reset layer-level alphas on dense layers (no MoE gate) too.

GLM-5.3 layers 0-2 are dense. "enabled: false" used to zero only gate layers, so their pre_attn alphas
survived and a later base config left outputs intervened.
"""

import importlib.util
import json
import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from conftest import _load_capture_module, _make_mock_model

_SRT = Path(__file__).resolve().parents[2] / "python" / "sglang" / "srt"
H, N_LAYERS, DENSE = 32, 5, (0, 1, 2)
_MODS: dict = {}


@pytest.fixture(autouse=True)
def _real_capture_modules(monkeypatch):
    """Fresh real capture modules under their canonical names for this test only (other test files stub
    some of them at collection time); restored by monkeypatch."""
    dp_attn = MagicMock()
    dp_attn.get_attention_tp_size = MagicMock(return_value=1)
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.dp_attention", dp_attn)
    ctx = MagicMock()
    ctx.get_parallel = MagicMock(return_value=SimpleNamespace(attn_tp_size=1, attn_dp_size=1))
    ctx.get_exec = MagicMock(return_value=SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=None)))
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", ctx)
    if "sglang.srt.layers" not in sys.modules:
        pkg = types.ModuleType("sglang.srt.layers")
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, "sglang.srt.layers", pkg)
    _load_capture_module("config.py")
    names = ["config", "intervention", "intervention_watcher"]
    if (_SRT / "capture" / "pre_attn_multi.py").exists():
        names.append("pre_attn_multi")
    for name in names + ["buffer_registry"]:
        full = f"sglang.srt.capture.{name}"
        spec = importlib.util.spec_from_file_location(full, _SRT / "capture" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, full, mod)
        spec.loader.exec_module(mod)
        _MODS[name] = mod
    yield
    _MODS.clear()


def _dense_model():
    model = _make_mock_model(SimpleNamespace(hidden_size=H, n_routed_experts=8), n_layers=N_LAYERS)
    for i in DENSE:
        del model.model.layers[i].mlp.gate  # dense layer: no router
    return model


def _intervened(tmp_path):
    d = tmp_path / "d.pt"
    g = torch.Generator().manual_seed(0)
    torch.save({f"layer_{i}": torch.randn(H, generator=g) for i in range(N_LAYERS)}, d)
    return {"enabled": True, "layers": list(range(N_LAYERS)),
            "pre_attn_intervention": {"enabled": True, "direction_path": str(d), "alpha": 0.0,
                                      "alpha_per_layer": {str(i): 1.0 + i for i in range(N_LAYERS)}}}


def _start(tmp_path, cfg):
    path = tmp_path / "intervention_control.json"
    path.write_text(json.dumps(cfg))
    model = _dense_model()
    _MODS["buffer_registry"].register_intervention_buffers(model, control_path=path)
    wt = _MODS["intervention_watcher"]
    wt._model = model
    wt._last_config = json.loads(path.read_text())
    return model, path, wt


def _alphas(model):
    return [float(lyr._pre_attn_alpha_p.abs().sum()) for lyr in model.model.layers]


def test_disable_zeroes_pre_attn_on_dense_layers(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    model, path, wt = _start(tmp_path, _intervened(tmp_path))
    assert all(a > 0 for a in _alphas(model))
    path.write_text(json.dumps({"enabled": False}))
    wt._reload_config(path)
    assert _alphas(model) == [0.0] * N_LAYERS
    assert f"all buffers zeroed (2 gate layers, {N_LAYERS} pre_attn layers)" in caplog.text


def test_base_after_disable_stays_baseline_on_dense_layers(tmp_path):
    model, path, wt = _start(tmp_path, _intervened(tmp_path))
    path.write_text(json.dumps({"enabled": False}))
    wt._reload_config(path)
    path.write_text(json.dumps({"enabled": True, "layers": list(range(N_LAYERS))}))  # base: pre_attn absent
    wt._reload_config(path)
    assert _alphas(model) == [0.0] * N_LAYERS


def test_config_form_workaround_zeroes_dense_layers(tmp_path):
    cfg = _intervened(tmp_path)
    model, path, wt = _start(tmp_path, cfg)
    base = json.loads(json.dumps(cfg))
    base["pre_attn_intervention"]["alpha_per_layer"] = {str(i): 0.0 for i in range(N_LAYERS)}
    path.write_text(json.dumps(base))
    wt._reload_config(path)
    assert _alphas(model) == [0.0] * N_LAYERS


def test_disable_zeroes_rank_k_alphas_on_dense_layers(tmp_path):
    g = torch.Generator().manual_seed(1)
    q = torch.linalg.qr(torch.randn(H, 2, generator=g))[0].T
    f1, f2 = tmp_path / "a.pt", tmp_path / "b.pt"
    torch.save({f"layer_{i}": q[0] for i in range(N_LAYERS)}, f1)
    torch.save({f"layer_{i}": q[1] for i in range(N_LAYERS)}, f2)
    model, path, wt = _start(tmp_path, {"enabled": True, "layers": list(range(N_LAYERS)), "pre_attn_intervention": {
        "enabled": True, "max_directions": 3,
        "directions": [{"path": str(f1), "alpha": 1.0}, {"path": str(f2), "alpha": 2.0}]}})
    assert all(lyr._pre_attn_alphas_p.any() for lyr in model.model.layers)
    path.write_text(json.dumps({"enabled": False}))
    wt._reload_config(path)
    assert all(not lyr._pre_attn_alphas_p.any() for lyr in model.model.layers)


def _watch_lines(caplog):
    import re
    return [r.getMessage() for r in caplog.records if re.search(
        r"\[intervention\].*(Reloaded config|no effective changes|Failed to parse config)", r.getMessage())]


@pytest.mark.parametrize("case", ["partial_file", "missing_file"])
def test_path_change_to_incomplete_direction_is_refused_not_stale(tmp_path, caplog, case):
    """BUG-225: a path change must never leave a target layer on its old direction and alpha."""
    caplog.set_level(logging.INFO)
    cfg = _intervened(tmp_path)
    model, path, wt = _start(tmp_path, cfg)
    new = json.loads(json.dumps(cfg))
    if case == "partial_file":
        part = tmp_path / "partial.pt"
        torch.save({f"layer_{i}": torch.ones(H) for i in range(N_LAYERS - 1)}, part)  # no layer_4
        new["pre_attn_intervention"]["direction_path"] = str(part)
    else:
        new["pre_attn_intervention"]["direction_path"] = str(tmp_path / "absent.pt")
    path.write_text(json.dumps(new))
    wt._reload_config(path)
    assert _alphas(model) == [0.0] * N_LAYERS
    lines = _watch_lines(caplog)
    assert len(lines) == 1 and "Failed to parse config" in lines[0] and "REFUSED" in lines[0]


def test_path_change_to_complete_direction_reloads(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    cfg = _intervened(tmp_path)
    model, path, wt = _start(tmp_path, cfg)
    full = tmp_path / "full.pt"
    torch.save({f"layer_{i}": torch.ones(H) for i in range(N_LAYERS)}, full)
    new = json.loads(json.dumps(cfg))
    new["pre_attn_intervention"]["direction_path"] = str(full)
    path.write_text(json.dumps(new))
    wt._reload_config(path)
    assert [float(lyr._pre_attn_alpha_p[0]) for lyr in model.model.layers] == [1.0 + i for i in range(N_LAYERS)]
    assert torch.allclose(model.model.layers[4]._pre_attn_direction_p[0], torch.ones(H) / H ** 0.5, atol=1e-6)
    lines = _watch_lines(caplog)
    assert len(lines) == 1 and "Reloaded config" in lines[0]

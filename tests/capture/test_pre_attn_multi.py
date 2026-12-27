"""Multi-direction (rank-k) pre_attn intervention: h -= sum_j alpha_j (h . d_j) d_j per layer.

max_directions 1 (default) must stay the first release/v41 commit's rank-1 code byte for byte; the rank-k path is chosen at
startup only, is an exact no-op at alpha 0, and refuses (never repairs) invalid direction sets.
"""

import importlib.util
import json
import logging
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from conftest import _load_capture_module, _make_mock_model

TIP = "af26e74b586e48ab2cf756e1632701fa73273332"
REPO = Path(__file__).resolve().parents[2]
_SRT = REPO / "python" / "sglang" / "srt"
H, ROWS = 64, 32


def _iv():
    return _MODS["intervention"]


def _tip_iv(tmp_path_factory):
    src = subprocess.run(["git", "-C", str(REPO), "show", f"{TIP}:python/sglang/srt/capture/intervention.py"],
                         check=True, capture_output=True, text=True).stdout
    p = tmp_path_factory.mktemp("tip") / "intervention_tip.py"
    p.write_text(src)
    spec = importlib.util.spec_from_file_location("_r2_tip_intervention", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_MODS: dict = {}


@pytest.fixture(autouse=True)
def _real_capture_modules(monkeypatch):
    """Fresh real capture modules under their canonical names for this test only (other test files stub
    some of them in sys.modules at collection time); restored afterwards by monkeypatch."""
    dp_attn = MagicMock()
    dp_attn.get_attention_tp_size = MagicMock(return_value=1)
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.dp_attention", dp_attn)
    ctx = MagicMock()
    ctx.get_parallel = MagicMock(return_value=types.SimpleNamespace(attn_tp_size=1, attn_dp_size=1))
    # No prefill or tail graphs: the shared scratch is sized from decode rows only (GCI merge).
    ctx.get_exec = MagicMock(return_value=types.SimpleNamespace(graph=types.SimpleNamespace(cuda_graph_config=None)))
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", ctx)
    if "sglang.srt.layers" not in sys.modules:
        pkg = types.ModuleType("sglang.srt.layers")
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, "sglang.srt.layers", pkg)
    _load_capture_module("config.py")  # ensures the parent packages exist
    for name in ("config", "intervention", "intervention_watcher", "pre_attn_multi", "buffer_registry"):
        full = f"sglang.srt.capture.{name}"
        spec = importlib.util.spec_from_file_location(full, _SRT / "capture" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, full, mod)
        spec.loader.exec_module(mod)
        _MODS[name] = mod
    yield
    _MODS.clear()


def _modules():
    return _MODS["config"], _MODS["buffer_registry"], _MODS["intervention_watcher"]


def _orth(k, seed=0, n_layers=1):
    g = torch.Generator().manual_seed(seed)
    return [torch.linalg.qr(torch.randn(H, k, generator=g))[0].T.contiguous() for _ in range(n_layers)]


def _legacy_layer(direction, alpha):
    m = nn.Module()
    m.register_buffer("_pre_attn_direction_p", direction.unsqueeze(0).clone())
    m.register_buffer("_pre_attn_alpha_p", torch.tensor([alpha]))
    m.register_buffer("_pre_attn_proj", torch.zeros(ROWS))
    m.register_buffer("_residual_hs_f32", torch.zeros(ROWS, H))
    return m


def _multi_layer(dirs, alphas, n_profiles=1):
    m = _legacy_layer(torch.zeros(H), 0.0)
    k = dirs.shape[0]
    m.register_buffer("_pre_attn_dirs_p", torch.zeros(n_profiles, k, H))
    m.register_buffer("_pre_attn_alphas_p", torch.zeros(n_profiles, k))
    m._pre_attn_dirs_p[0].copy_(dirs)
    m._pre_attn_alphas_p[0].copy_(torch.tensor(alphas))
    m.register_buffer("_pre_attn_projs", torch.zeros(ROWS, k))
    m._pre_attn_rank = k
    return m


def _h(bs=20, seed=7, dtype=torch.bfloat16):
    return torch.randn(bs, H, generator=torch.Generator().manual_seed(seed)).to(dtype)


FB0 = SimpleNamespace(intervention_profile_idx=0)


@pytest.mark.parametrize("bs", [5, ROWS, ROWS + 9])  # scratch and eager fallback
def test_rank1_path_is_byte_identical_to_the_tip(bs, tmp_path_factory):
    d = _orth(1)[0][0]
    a = _iv().apply_pre_attn_direction(_legacy_layer(d, 1.7), _h(bs), FB0)
    b = _tip_iv(tmp_path_factory).apply_pre_attn_direction(_legacy_layer(d, 1.7), _h(bs), FB0)
    assert a.dtype == b.dtype and torch.equal(a, b)


@pytest.mark.parametrize("bs", [5, ROWS + 9])
def test_rank_k_matches_float64_reference(bs):
    D = _orth(3)[0]
    al = [1.3, -0.4, 2.2]
    h = _h(bs, dtype=torch.float32)
    got = _iv().apply_pre_attn_direction(_multi_layer(D, al), h.clone(), FB0)
    hd, Dd = h.double(), D.double()
    ref = hd - ((hd @ Dd.T) * torch.tensor(al, dtype=torch.float64)) @ Dd
    assert torch.allclose(got.double(), ref, atol=1e-5, rtol=1e-5)


def test_alpha_zero_is_an_exact_no_op():
    h = _h(ROWS)
    got = _iv().apply_pre_attn_direction(_multi_layer(_orth(3)[0], [0.0, 0.0, 0.0]), h.clone(), FB0)
    assert torch.equal(got, h)


def test_rank_k_single_slot_matches_rank1_closely():
    D = _orth(3)[0]
    h = _h(ROWS, dtype=torch.float32)
    a = _iv().apply_pre_attn_direction(_multi_layer(D, [1.9, 0.0, 0.0]), h.clone(), FB0)
    b = _iv().apply_pre_attn_direction(_legacy_layer(D[0], 1.9), h.clone(), FB0)
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)


def test_profile_index_selects_the_profile_buffers():
    D = _orth(2)[0]
    m = _multi_layer(D, [0.0, 0.0], n_profiles=2)
    m._pre_attn_dirs_p[1].copy_(D)
    m._pre_attn_alphas_p[1].copy_(torch.tensor([1.0, 1.0]))
    h = _h(4, dtype=torch.float32)
    assert torch.equal(_iv().apply_pre_attn_direction(m, h.clone(), FB0), h)
    out = _iv().apply_pre_attn_direction(m, h.clone(), SimpleNamespace(intervention_profile_idx=1))
    assert torch.allclose(out @ D.T, torch.zeros(4, 2), atol=1e-5)  # both components removed


# ---- startup registration + loading, and hot reload -------------------------------------------------------

def _cfg_model(n_layers=3):
    return _make_mock_model(SimpleNamespace(hidden_size=H, n_routed_experts=8), n_layers=n_layers)


def _save(tmp_path, name, vecs):
    p = tmp_path / name
    torch.save({f"layer_{i}": v for i, v in vecs.items()}, p)
    return str(p)


def _control(tmp_path, section, **top):
    p = tmp_path / "intervention_control.json"
    p.write_text(json.dumps({"enabled": True, "layers": [0, 1, 2], "pre_attn_intervention": section, **top}))
    return p


def _two_files(tmp_path, n_layers=3):
    Ds = _orth(2, seed=3, n_layers=n_layers)
    f1 = _save(tmp_path, "d1.pt", {i: Ds[i][0] for i in range(n_layers)})
    f2 = _save(tmp_path, "d2.pt", {i: Ds[i][1] for i in range(n_layers)})
    return Ds, f1, f2


def test_startup_loads_rank_k_with_per_layer_alphas(tmp_path):
    _, br, _ = _modules()
    Ds, f1, f2 = _two_files(tmp_path)
    path = _control(tmp_path, {"enabled": True, "max_directions": 3, "directions": [
        {"path": f1, "alpha": 0.5, "alpha_per_layer": {"1": 2.0}},
        {"path": f2, "alpha_per_layer": {"0": -1.0, "2": 3.0}}]})
    model = _cfg_model()
    br.register_intervention_buffers(model, control_path=path)
    L = model.model.layers
    assert all(lyr._pre_attn_rank == 3 for lyr in L) and L[0]._pre_attn_dirs_p.shape == (1, 3, H)
    assert torch.allclose(L[1]._pre_attn_dirs_p[0, :2], Ds[1], atol=1e-6)
    assert L[0]._pre_attn_alphas_p[0].tolist() == [0.5, -1.0, 0.0]
    assert L[1]._pre_attn_alphas_p[0].tolist() == [2.0, 0.0, 0.0]
    assert L[2]._pre_attn_alphas_p[0].tolist() == [0.5, 3.0, 0.0]


def test_startup_default_is_the_rank1_path(tmp_path):
    _, br, _ = _modules()
    _, f1, _ = _two_files(tmp_path)
    model = _cfg_model()
    br.register_intervention_buffers(model, control_path=_control(
        tmp_path, {"enabled": True, "direction_path": f1, "alpha": 1.0}))
    assert all(not hasattr(lyr, "_pre_attn_dirs_p") and not hasattr(lyr, "_pre_attn_rank")
               for lyr in model.model.layers)
    assert model.model.layers[0]._pre_attn_alpha_p.tolist() == [1.0]


def test_legacy_form_in_rank_k_mode_is_slot_0(tmp_path):
    _, br, _ = _modules()
    Ds, f1, _ = _two_files(tmp_path)
    model = _cfg_model()
    br.register_intervention_buffers(model, control_path=_control(
        tmp_path, {"enabled": True, "max_directions": 3, "direction_path": f1, "alpha": 1.5}))
    L = model.model.layers
    assert L[2]._pre_attn_alphas_p[0].tolist() == [1.5, 0.0, 0.0]
    assert torch.allclose(L[2]._pre_attn_dirs_p[0, 0], Ds[2][0], atol=1e-6)


@pytest.mark.parametrize("case", ["non_orthonormal", "too_many", "missing_layer", "directions_at_rank1",
                                  "bad_max", "max_disagrees"])
def test_startup_refusals(tmp_path, case):
    cfgm, br, _ = _modules()
    Ds, f1, f2 = _two_files(tmp_path)
    sec = {"enabled": True, "max_directions": 3, "directions": [{"path": f1, "alpha": 1.0}, {"path": f2, "alpha": 1.0}]}
    top = {}
    if case == "non_orthonormal":
        sec["directions"][1]["path"] = _save(tmp_path, "d3.pt", {i: Ds[i][0] + 0.1 * Ds[i][1] for i in range(3)})
    elif case == "too_many":
        sec["directions"] = sec["directions"] * 2
    elif case == "missing_layer":
        sec["directions"][1]["path"] = _save(tmp_path, "d4.pt", {0: Ds[0][1], 1: Ds[1][1]})
    elif case == "directions_at_rank1":
        del sec["max_directions"]
    elif case == "bad_max":
        sec["max_directions"] = 5
    elif case == "max_disagrees":
        top = {"profiles": {"a": {"pre_attn_intervention": dict(sec)},
                            "b": {"pre_attn_intervention": dict(sec, max_directions=2)}}}
    want = {"non_orthonormal": "not orthonormal", "too_many": "max_directions=3", "missing_layer": "no vector",
            "directions_at_rank1": "needs a server started", "bad_max": "must be an int",
            "max_disagrees": "differs across profiles"}[case]
    with pytest.raises(cfgm.CaptureConfigError, match=want):
        br.register_intervention_buffers(_cfg_model(), control_path=_control(tmp_path, sec, **top))


def _watcher_setup(tmp_path, wt, br, sec):
    path = _control(tmp_path, sec)
    model = _cfg_model()
    br.register_intervention_buffers(model, control_path=path)
    wt._model = model
    wt._last_config = json.loads(path.read_text())
    return model, path


def test_hot_reload_updates_in_place(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    _, br, wt = _modules()
    _, f1, f2 = _two_files(tmp_path)
    sec = {"enabled": True, "max_directions": 3, "directions": [{"path": f1, "alpha": 1.0}]}
    model, path = _watcher_setup(tmp_path, wt, br, sec)
    L = model.model.layers
    ptrs = [(lyr._pre_attn_dirs_p.data_ptr(), lyr._pre_attn_alphas_p.data_ptr()) for lyr in L]
    sec2 = dict(sec, directions=[{"path": f1, "alpha": 1.0}, {"path": f2, "alpha_per_layer": {"1": 0.25}}])
    path.write_text(json.dumps({"enabled": True, "layers": [0, 1, 2], "pre_attn_intervention": sec2}))
    wt._reload_config(path)
    assert [(lyr._pre_attn_dirs_p.data_ptr(), lyr._pre_attn_alphas_p.data_ptr()) for lyr in L] == ptrs
    assert L[1]._pre_attn_alphas_p[0].tolist() == [1.0, 0.25, 0.0]
    assert L[0]._pre_attn_alphas_p[0].tolist() == [1.0, 0.0, 0.0]
    assert "Reloaded config" in caplog.text and "Failed to parse config" not in caplog.text


@pytest.mark.parametrize("bad", ["non_orthonormal", "max_change"])
def test_refused_reload_fails_closed(tmp_path, bad, caplog):
    caplog.set_level(logging.INFO)
    _, br, wt = _modules()
    Ds, f1, f2 = _two_files(tmp_path)
    sec = {"enabled": True, "max_directions": 3, "directions": [{"path": f1, "alpha": 1.0}]}
    model, path = _watcher_setup(tmp_path, wt, br, sec)
    if bad == "non_orthonormal":
        f3 = _save(tmp_path, "d3.pt", {i: Ds[i][0] + 0.2 * Ds[i][1] for i in range(3)})
        sec2 = dict(sec, directions=[{"path": f1, "alpha": 1.0}, {"path": f3, "alpha": 1.0}])
    else:
        sec2 = dict(sec, max_directions=2)
    path.write_text(json.dumps({"enabled": True, "layers": [0, 1, 2], "pre_attn_intervention": sec2}))
    wt._reload_config(path)
    assert all(not lyr._pre_attn_alphas_p.any() for lyr in model.model.layers)
    assert "REFUSED pre_attn config" in caplog.text
    assert ("not orthonormal" if bad == "non_orthonormal" else "!= startup 3") in caplog.text
    # The per-rank watcher line that reload-confirming drivers read must be the failure line, alone.
    import re
    watch = [r.getMessage() for r in caplog.records if re.search(
        r"\[intervention\].*(Reloaded config|no effective changes|Failed to parse config)", r.getMessage())]
    assert len(watch) == 1 and "Failed to parse config" in watch[0] and "REFUSED" in watch[0]


def test_disable_zeroes_rank_k_alphas(tmp_path):
    _, br, wt = _modules()
    _, f1, _ = _two_files(tmp_path)
    sec = {"enabled": True, "max_directions": 3, "directions": [{"path": f1, "alpha": 1.0}]}
    model, path = _watcher_setup(tmp_path, wt, br, sec)
    path.write_text(json.dumps({"enabled": True, "layers": [0, 1, 2],
                                "pre_attn_intervention": dict(sec, enabled=False)}))
    wt._reload_config(path)
    assert all(not lyr._pre_attn_alphas_p.any() for lyr in model.model.layers)


def _watch_lines(caplog):
    import re
    return [r.getMessage() for r in caplog.records if re.search(
        r"\[intervention\].*(Reloaded config|no effective changes|Failed to parse config)", r.getMessage())]


def test_identical_rewrite_of_a_refused_config_is_refused_again(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    _, br, wt = _modules()
    Ds, f1, _ = _two_files(tmp_path)
    sec = {"enabled": True, "max_directions": 3, "directions": [{"path": f1, "alpha": 1.0}]}
    model, path = _watcher_setup(tmp_path, wt, br, sec)
    f3 = _save(tmp_path, "d3.pt", {i: Ds[i][0] + 0.2 * Ds[i][1] for i in range(3)})
    bad = {"enabled": True, "layers": [0, 1, 2], "pre_attn_intervention": dict(
        sec, directions=[{"path": f1, "alpha": 1.0}, {"path": f3, "alpha": 1.0}])}
    for _ in range(2):  # the same refused content written twice
        caplog.clear()
        path.write_text(json.dumps(bad))
        wt._reload_config(path)
        lines = _watch_lines(caplog)
        assert len(lines) == 1 and "Failed to parse config" in lines[0] and "REFUSED" in lines[0]
        assert all(not lyr._pre_attn_alphas_p.any() for lyr in model.model.layers)


def test_watcher_refuses_directions_form_on_a_rank1_server(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    _, br, wt = _modules()
    _, f1, f2 = _two_files(tmp_path)
    model, path = _watcher_setup(tmp_path, wt, br, {"enabled": True, "direction_path": f1, "alpha": 1.0})
    assert not hasattr(model.model.layers[0], "_pre_attn_dirs_p")
    path.write_text(json.dumps({"enabled": True, "layers": [0, 1, 2], "pre_attn_intervention": {
        "enabled": True, "directions": [{"path": f1, "alpha": 1.0}, {"path": f2, "alpha": 1.0}]}}))
    wt._reload_config(path)
    lines = _watch_lines(caplog)
    assert len(lines) == 1 and "Failed to parse config" in lines[0] and "REFUSED" in lines[0]
    assert all(lyr._pre_attn_alpha_p[0] == 0.0 for lyr in model.model.layers)


@pytest.mark.parametrize("off,ok", [(1.5e-3, False), (0.5e-3, True)])
def test_orthonormality_tolerance_boundary(tmp_path, off, ok):
    cfgm, br, _ = _modules()
    Ds = _orth(2, seed=5, n_layers=3)
    # d2' = cos(t) d2 + sin(t) d1 has d1 . d2' = sin(t) = off exactly (unit norm kept)
    import math
    t = math.asin(off)
    mixed = {i: math.cos(t) * Ds[i][1] + math.sin(t) * Ds[i][0] for i in range(3)}
    f1 = _save(tmp_path, "b1.pt", {i: Ds[i][0] for i in range(3)})
    f2 = _save(tmp_path, "b2.pt", mixed)
    path = _control(tmp_path, {"enabled": True, "max_directions": 3,
                               "directions": [{"path": f1, "alpha": 1.0}, {"path": f2, "alpha": 1.0}]})
    if ok:
        model = _cfg_model()
        br.register_intervention_buffers(model, control_path=path)
        assert model.model.layers[0]._pre_attn_alphas_p[0].tolist() == [1.0, 1.0, 0.0]
    else:
        with pytest.raises(cfgm.CaptureConfigError, match="not orthonormal"):
            br.register_intervention_buffers(_cfg_model(), control_path=path)

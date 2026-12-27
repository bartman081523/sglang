"""Graph-compatible interventions (GCI): device-side profile selection and the shared scratch.

Prefill CUDA graphs and DSV4 replay-tail graphs must apply the forward's profile, not the
capture-time one (BUG-178/182), and every captured shape must fit the scratch (BUG-151).
"""

import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from conftest import _load_capture_module, _make_mock_model

H = 64
P = 3
ROWS = 32
MAX_DIRS = 16


def _intervention():
    return _load_capture_module("intervention.py")


def _registry(monkeypatch, graph_cfg=None, attn_dp=1):
    _load_capture_module("config.py")
    _intervention()
    ctx = MagicMock()
    ctx.get_parallel = MagicMock(return_value=SimpleNamespace(attn_tp_size=1, attn_dp_size=attn_dp))
    ctx.get_exec = MagicMock(return_value=SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=graph_cfg)))
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", ctx)
    if "sglang.srt.layers" not in sys.modules:
        pkg = types.ModuleType("sglang.srt.layers")
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, "sglang.srt.layers", pkg)
    return _load_capture_module("buffer_registry.py")


@pytest.fixture(autouse=True)
def _reset_state():
    iv = _intervention()
    saved = iv.get_gci_state()
    iv.set_gci_state(None)
    yield
    iv.set_gci_state(saved)


def _layer(seed: int = 0) -> nn.Module:
    g = torch.Generator().manual_seed(seed)
    layer = nn.Module()
    layer.register_buffer("_pre_attn_direction_p", torch.randn(P, H, generator=g))
    layer.register_buffer("_pre_attn_alpha_p", torch.tensor([0.0, 0.7, -1.3]))
    layer.register_buffer("_residual_dirs_p", torch.randn(P, MAX_DIRS, H, generator=g))
    layer.register_buffer("_residual_alphas_p", torch.randn(P, MAX_DIRS, generator=g))
    layer.register_buffer("_post_layer_dirs_p", torch.randn(P, MAX_DIRS, H, generator=g))
    layer.register_buffer("_post_layer_alphas_p", torch.randn(P, MAX_DIRS, generator=g))
    layer.register_buffer("_residual_hs_f32", torch.zeros(ROWS, H))
    layer.register_buffer("_residual_projs", torch.zeros(ROWS, MAX_DIRS))
    layer.register_buffer("_residual_correction", torch.zeros(ROWS, H))
    layer.register_buffer("_pre_attn_proj", torch.zeros(ROWS))
    return layer


def _moe(seed: int = 1) -> nn.Module:
    g = torch.Generator().manual_seed(seed)
    moe = nn.Module()
    moe.register_buffer("_shared_expert_direction_p", torch.randn(P, H, generator=g))
    moe.register_buffer("_shared_expert_alpha_p", torch.tensor([0.0, 0.5, 2.0]))
    moe.register_buffer("_shared_expert_hs_f32", torch.zeros(ROWS, H))
    moe.register_buffer("_shared_expert_proj", torch.zeros(ROWS))
    moe.register_buffer("_shared_expert_out", torch.zeros(ROWS, H, dtype=torch.bfloat16))
    return moe


def _fb(idx: int):
    return SimpleNamespace(intervention_profile_idx=idx)


def _hidden(bs: int = 20, seed: int = 7) -> torch.Tensor:
    return torch.randn(bs, H, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


HOOKS = ["apply_pre_attn_direction", "apply_residual_direction", "apply_post_layer_direction"]


def _run(iv, hook: str, profile: int, hidden: torch.Tensor) -> torch.Tensor:
    if hook == "apply_shared_expert_intervention":
        return iv.apply_shared_expert_intervention(_moe(), hidden.clone(), _fb(profile)).clone()
    return getattr(iv, hook)(_layer(), hidden.clone(), _fb(profile))


@pytest.mark.parametrize("hook", HOOKS + ["apply_shared_expert_intervention"])
@pytest.mark.parametrize("profile", range(P))
def test_device_selection_bitwise_equals_host_index(hook, profile):
    iv = _intervention()
    hidden = _hidden()
    ref = _run(iv, hook, profile, hidden)
    iv.set_gci_state(iv.GciState(device=torch.device("cpu"), hidden_size=H, n_profiles=P))
    iv.set_forward_profile(profile)  # the shared-expert hook only reads the buffer
    out = _run(iv, hook, profile, hidden)
    assert torch.equal(out, ref)


@pytest.mark.parametrize("hook", HOOKS)
def test_eager_hook_syncs_device_profile(hook):
    iv = _intervention()
    state = iv.GciState(device=torch.device("cpu"), hidden_size=H, n_profiles=P)
    iv.set_gci_state(state)
    getattr(iv, hook)(_layer(), _hidden(), _fb(2))
    assert int(state.profile) == 2 and state.host_profile == 2


def test_shared_expert_hook_never_writes_profile():
    iv = _intervention()
    state = iv.GciState(device=torch.device("cpu"), hidden_size=H, n_profiles=P)
    iv.set_gci_state(state)
    iv.apply_shared_expert_intervention(_moe(), _hidden(), _fb(2))
    assert int(state.profile) == 0 and state.host_profile == 0


@pytest.mark.parametrize("hook", HOOKS + ["apply_shared_expert_intervention"])
def test_capture_reads_device_profile_not_host_index(hook, monkeypatch):
    """Under capture the hook must follow the device buffer: replay applies the forward's profile."""
    iv = _intervention()
    hidden = _hidden()
    want = _run(iv, hook, 2, hidden)
    iv.set_gci_state(iv.GciState(device=torch.device("cpu"), hidden_size=H, n_profiles=P))
    iv.set_forward_profile(2)
    monkeypatch.setattr(iv, "_is_capturing", lambda: True)
    got = _run(iv, hook, 0, hidden)  # capture-time host index differs from the device profile
    assert torch.equal(got, want)
    assert iv.get_gci_state().host_profile == 2


def test_profile_switch_on_one_buffer_set():
    iv = _intervention()
    layer, hidden = _layer(), _hidden()
    refs = {p: iv.apply_pre_attn_direction(_layer(), hidden.clone(), _fb(p)) for p in range(P)}
    iv.set_gci_state(iv.GciState(device=torch.device("cpu"), hidden_size=H, n_profiles=P))
    for p in (2, 0, 1, 2, 0):
        assert torch.equal(iv.apply_pre_attn_direction(layer, hidden.clone(), _fb(p)), refs[p])


@pytest.mark.parametrize("hook", HOOKS)
def test_zero_alpha_profile_is_bitwise_noop(hook):
    iv = _intervention()
    iv.set_gci_state(iv.GciState(device=torch.device("cpu"), hidden_size=H, n_profiles=P))
    layer = _layer()
    layer._pre_attn_alpha_p.zero_()
    layer._residual_alphas_p.zero_()
    layer._post_layer_alphas_p.zero_()
    hidden = _hidden()
    out = getattr(iv, hook)(layer, hidden.clone(), _fb(1))
    assert torch.equal(out, hidden)


def test_set_forward_profile_rejects_out_of_range_and_capture(monkeypatch):
    iv = _intervention()
    iv.set_gci_state(iv.GciState(device=torch.device("cpu"), hidden_size=H, n_profiles=P))
    with pytest.raises(ValueError):
        iv.set_forward_profile(P)
    monkeypatch.setattr(iv, "_is_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="during CUDA graph capture"):
        iv.set_forward_profile(1)


def test_set_forward_profile_without_interventions_is_noop():
    iv = _intervention()
    iv.set_forward_profile(5)  # no state registered: nothing to select


def test_captured_shape_beyond_shared_scratch_still_raises(monkeypatch):
    iv = _intervention()
    iv.set_gci_state(iv.GciState(device=torch.device("cpu"), hidden_size=H, n_profiles=P))
    monkeypatch.setattr(iv, "_is_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="exceeds the 32-row scratch"):
        iv.apply_pre_attn_direction(_layer(), _hidden(bs=ROWS + 1), _fb(0))


# ---- registration: shared scratch, sizing, state ---------------------------------------------

def _register(br, model, cfg):
    import json
    import tempfile
    from pathlib import Path

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(cfg, f)
    return br.register_intervention_buffers(model, control_path=Path(f.name))


_CFG = {"enabled": True, "pre_attn_intervention": {"enabled": False}, "shared_expert_intervention": True}


def test_scratch_is_shared_across_layers_and_separate_for_shared_expert(deepseek_config, monkeypatch):
    br = _registry(monkeypatch)
    model = _make_mock_model(deepseek_config, n_layers=3, has_shared_experts=True)
    _register(br, model, _CFG)
    layers = list(model.model.layers)
    for name in ("_residual_hs_f32", "_residual_projs", "_residual_correction", "_pre_attn_proj"):
        assert len({getattr(l, name).data_ptr() for l in layers}) == 1, name
    se_ptrs = {l.mlp._shared_expert_hs_f32.data_ptr() for l in layers}
    assert len(se_ptrs) == 1
    assert se_ptrs.isdisjoint({layers[0]._residual_hs_f32.data_ptr(), layers[0]._residual_correction.data_ptr()})
    assert _intervention().get_gci_state() is not None


def test_fused_shared_experts_allocate_no_shared_expert_scratch(deepseek_config, monkeypatch):
    """Fused shared experts (shared_experts=None, e.g. GLM-5.3) never run the hook: no SE scratch."""
    br = _registry(monkeypatch)
    model = _make_mock_model(deepseek_config, n_layers=2, has_shared_experts=True)
    for layer in model.model.layers:
        layer.mlp.shared_experts = None
    _register(br, model, _CFG)
    assert all(l.mlp._shared_expert_hs_f32 is None for l in model.model.layers)


def test_scratch_rows_cover_resolved_prefill_buckets(deepseek_config, monkeypatch):
    graph_cfg = SimpleNamespace(prefill=SimpleNamespace(backend="breakable", bs=[512, 3000, 8000]))
    br = _registry(monkeypatch, graph_cfg)
    runner_mod = types.ModuleType("sglang.srt.model_executor.runner.prefill_cuda_graph_runner")
    # The resolved list may round buckets up; sizing must follow it, not the raw config.
    runner_mod.get_prefill_num_tokens_to_capture = lambda bs: sorted({-(-n // 1024) * 1024 for n in bs})
    monkeypatch.setitem(sys.modules, runner_mod.__name__, runner_mod)
    model = _make_mock_model(deepseek_config, n_layers=2)
    _register(br, model, {"enabled": True})
    assert model.model.layers[0]._residual_hs_f32.shape[0] == 8192


def test_scratch_rows_cover_replay_tail(deepseek_config, monkeypatch):
    br = _registry(monkeypatch)
    model = _make_mock_model(deepseek_config, n_layers=2)
    model.model.decoder_replay_tail = SimpleNamespace(runner=SimpleNamespace(max_rows=2048))
    _register(br, model, {"enabled": True})
    assert model.model.layers[0]._residual_hs_f32.shape[0] == 2048


@pytest.mark.parametrize("backend", [None, "disabled"])
def test_no_prefill_graphs_keeps_decode_sizing(deepseek_config, backend, monkeypatch):
    graph_cfg = SimpleNamespace(prefill=SimpleNamespace(backend=backend, bs=[8192]))
    br = _registry(monkeypatch, graph_cfg)
    model = _make_mock_model(deepseek_config, n_layers=2)
    _register(br, model, {"enabled": True})
    assert model.model.layers[0]._residual_hs_f32.shape[0] == 256


def test_decode_rows_scale_with_attn_dp(deepseek_config, monkeypatch):
    br = _registry(monkeypatch, attn_dp=4)
    model = _make_mock_model(deepseek_config, n_layers=2)
    _register(br, model, {"enabled": True})
    assert model.model.layers[0]._residual_hs_f32.shape[0] == 1024


# ---- router-logit hooks (BUG-186) ------------------------------------------------------------

E = 24


def _gate(seed: int = 3) -> nn.Module:
    g = torch.Generator().manual_seed(seed)
    gate = nn.Module()
    gate.register_buffer("_gate_offset_composite_p", torch.randn(P, E, generator=g))
    floor = torch.full((P, E), float("-inf"))
    floor[1, ::3] = 0.25
    floor[2, 1::4] = -0.5
    gate.register_buffer("_logit_floor_p", floor)
    gate._gate_offset_composite = gate._gate_offset_composite_p[0]
    gate._logit_floor = gate._logit_floor_p[0]
    return gate


def _logits(seed: int = 9) -> torch.Tensor:
    return torch.randn(20, E, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("hook", ["apply_gate_offset", "apply_logit_floor"])
@pytest.mark.parametrize("profile", range(P))
def test_gate_hooks_apply_the_forward_profile(hook, profile):
    iv = _intervention()
    gate, logits = _gate(), _logits()
    if hook == "apply_gate_offset":
        want = logits + gate._gate_offset_composite_p[profile].unsqueeze(0)
    else:
        want = torch.maximum(logits, gate._logit_floor_p[profile].unsqueeze(0))
    iv.set_gci_state(iv.GciState(device=torch.device("cpu"), hidden_size=H, n_profiles=P, n_experts=E))
    iv.set_forward_profile(profile)
    assert torch.equal(getattr(iv, hook)(gate, logits.clone()), want)


@pytest.mark.parametrize("hook", ["apply_gate_offset", "apply_logit_floor"])
def test_gate_hooks_without_state_keep_profile0_alias(hook):
    iv = _intervention()
    gate, logits = _gate(), _logits()
    ref = getattr(iv, hook)(gate, logits.clone())
    iv.set_gci_state(iv.GciState(device=torch.device("cpu"), hidden_size=H, n_profiles=P, n_experts=E))
    assert torch.equal(getattr(iv, hook)(gate, logits.clone()), ref)  # device profile 0

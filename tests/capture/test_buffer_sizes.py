"""Buffer size computation and guard conditions.

Tests that register_capture_buffers() and register_intervention_buffers()
compute correct tensor shapes and respect guard conditions (MLA, shared experts).
"""

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn

from conftest import _load_capture_module, _make_mock_model


def _ensure_deps_loaded():
    """Load config and intervention modules first (buffer_registry depends on them)."""
    _load_capture_module("config.py")
    _load_capture_module("intervention.py")
    # Stub the lazy import target
    dp_attn = MagicMock()
    dp_attn.get_attention_tp_size = MagicMock(return_value=1)
    sys.modules.setdefault("sglang.srt.layers.dp_attention", dp_attn)
    # Intervention scratch sizing reads the runtime parallel context.
    runtime_ctx = MagicMock()
    runtime_ctx.get_parallel = MagicMock(return_value=SimpleNamespace(attn_tp_size=1, attn_dp_size=1))
    # No prefill or tail graphs: the shared scratch is sized from decode rows only.
    runtime_ctx.get_exec = MagicMock(return_value=SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=None)))
    sys.modules.setdefault("sglang.srt.runtime_context", runtime_ctx)
    # Stub sglang.srt.layers parent package
    import types
    for name in ("sglang.srt.layers",):
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = []
            pkg.__package__ = name
            sys.modules[name] = pkg
    return _load_capture_module("buffer_registry.py")


def _register_capture(br, model, extra_cfg=None, max_running_requests=None):
    cfg = {"enabled": True, "parallel_capture": False}
    if extra_cfg:
        cfg.update(extra_cfg)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(cfg, f)
        f.flush()
        return br.register_capture_buffers(
            model, control_path=Path(f.name),
            max_running_requests=max_running_requests,
        )


def _register_intervention(br, model, extra_cfg=None):
    cfg = {"enabled": True}
    if extra_cfg:
        cfg.update(extra_cfg)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(cfg, f)
        f.flush()
        return br.register_intervention_buffers(model, control_path=Path(f.name))


def test_gate_buffer_shapes_deepseek(deepseek_config):
    br = _ensure_deps_loaded()
    model = _make_mock_model(deepseek_config, n_layers=3, mlp_class_name="DeepseekV2MoE")
    _register_capture(br, model)

    gate = model.model.layers[0].mlp.gate
    assert hasattr(gate, "_routing_accum")
    assert gate._routing_accum.shape == (256,)
    assert gate._routing_max.shape == (256,)
    assert gate._routing_topk_accum.shape == (256,)


def test_gate_buffer_shapes_qwen3(qwen3_config):
    br = _ensure_deps_loaded()
    model = _make_mock_model(qwen3_config, n_layers=3, mlp_class_name="Qwen3MoeSparseMoeBlock")
    _register_capture(br, model)

    gate = model.model.layers[0].mlp.gate
    assert hasattr(gate, "_routing_accum")
    assert gate._routing_accum.shape == (128,)
    assert gate._routing_max.shape == (128,)
    assert gate._routing_topk_accum.shape == (128,)


def test_mla_buffer_guard_no_kv_rank(qwen3_config):
    br = _ensure_deps_loaded()
    model = _make_mock_model(qwen3_config, n_layers=3, mlp_class_name="Qwen3MoeSparseMoeBlock")
    _register_capture(br, model)

    attn = model.model.layers[0].self_attn
    assert not hasattr(attn, "_mla_accum")
    assert not hasattr(attn, "_mla_count")


def test_mla_buffer_guard_with_kv_rank(deepseek_config):
    br = _ensure_deps_loaded()
    model = _make_mock_model(deepseek_config, n_layers=3, mlp_class_name="DeepseekV2MoE")
    _register_capture(br, model)

    attn = model.model.layers[0].self_attn
    assert hasattr(attn, "_mla_accum")
    assert attn._mla_accum.shape == (512,)


def test_shared_expert_guard_qwen3(qwen3_config):
    br = _ensure_deps_loaded()
    model = _make_mock_model(
        qwen3_config, n_layers=3,
        mlp_class_name="Qwen3MoeSparseMoeBlock",
        has_shared_experts=False,
    )
    _register_intervention(br, model, {"shared_expert_intervention": True})

    mlp = model.model.layers[0].mlp
    assert not hasattr(mlp, "_shared_expert_direction")


def test_shared_expert_guard_deepseek(deepseek_config):
    br = _ensure_deps_loaded()
    model = _make_mock_model(
        deepseek_config, n_layers=3,
        mlp_class_name="DeepseekV2MoE",
        has_shared_experts=True,
    )
    _register_intervention(br, model, {"shared_expert_intervention": True})

    mlp = model.model.layers[0].mlp
    assert hasattr(mlp, "_shared_expert_direction")
    assert mlp._shared_expert_direction.shape == (7168,)


def test_parallel_max_slots_from_pool_alloc_size(deepseek_config):
    """BUG-016: max_slots raised to pool_alloc_size (max_num_reqs + 1)."""
    br = _ensure_deps_loaded()
    model = _make_mock_model(deepseek_config, n_layers=3, mlp_class_name="DeepseekV2MoE")
    _register_capture(
        br, model,
        extra_cfg={"parallel_capture": True, "max_slots": 4},
        max_running_requests=11,
    )

    gate = model.model.layers[0].mlp.gate
    assert gate._routing_accum.dim() == 2
    assert gate._routing_accum.shape[0] == 11

    layer = model.model.layers[0]
    assert layer._residual_accum.dim() == 2
    assert layer._residual_accum.shape[0] == 11


def test_parallel_max_slots_not_lowered(deepseek_config):
    """max_slots stays at config value when already >= pool_alloc_size."""
    br = _ensure_deps_loaded()
    model = _make_mock_model(deepseek_config, n_layers=3, mlp_class_name="DeepseekV2MoE")
    _register_capture(
        br, model,
        extra_cfg={"parallel_capture": True, "max_slots": 32},
        max_running_requests=9,
    )

    gate = model.model.layers[0].mlp.gate
    assert gate._routing_accum.shape[0] == 32


def test_parallel_expert_sel_buffers(deepseek_config):
    """BUG-025: expert_sel histogram buffers are 2D [max_slots, n_experts] in parallel mode."""
    br = _ensure_deps_loaded()
    model = _make_mock_model(deepseek_config, n_layers=3, mlp_class_name="DeepseekV2MoE")
    _register_capture(
        br, model,
        extra_cfg={
            "parallel_capture": True,
            "max_slots": 8,
            "capture_expert_selection": True,
        },
        max_running_requests=10,
    )

    gate = model.model.layers[0].mlp.gate
    # topk_ids may index fused shared experts, so selection buffers cover routed + shared.
    n_experts = deepseek_config.n_routed_experts + deepseek_config.n_shared_experts
    assert gate._capture_expert_sel_freq.dim() == 2
    assert gate._capture_expert_sel_freq.shape == (10, n_experts)
    assert gate._capture_expert_sel_wfreq.shape == (10, n_experts)
    assert gate._capture_expert_sel_count.shape == (10, 1)
    assert gate._capture_expert_sel_ones.dim() == 1


def test_legacy_expert_sel_buffers(deepseek_config):
    """BUG-025: legacy expert_sel histogram buffers are 1D [n_experts]."""
    br = _ensure_deps_loaded()
    model = _make_mock_model(deepseek_config, n_layers=3, mlp_class_name="DeepseekV2MoE")
    _register_capture(
        br, model,
        extra_cfg={"parallel_capture": False, "capture_expert_selection": True},
    )

    gate = model.model.layers[0].mlp.gate
    # topk_ids may index fused shared experts, so selection buffers cover routed + shared.
    n_experts = deepseek_config.n_routed_experts + deepseek_config.n_shared_experts
    assert gate._capture_expert_sel_freq.dim() == 1
    assert gate._capture_expert_sel_freq.shape == (n_experts,)
    assert gate._capture_expert_sel_wfreq.shape == (n_experts,)
    assert gate._capture_expert_sel_count.dim() == 1


def test_expert_sel_histogram_accumulation():
    """BUG-025: histogram correctly accumulates across multiple tokens."""
    _ensure_deps_loaded()
    cgc = _load_capture_module("cuda_graph_capture.py")

    n_experts = 8
    gate = torch.nn.Module()
    gate.register_buffer("_capture_expert_sel_freq", torch.zeros(n_experts))
    gate.register_buffer("_capture_expert_sel_wfreq", torch.zeros(n_experts))
    gate.register_buffer("_capture_expert_sel_count", torch.zeros(1, dtype=torch.int64))
    gate.register_buffer("_capture_expert_sel_ones", torch.ones(100, dtype=torch.float32))
    gate.register_buffer("_capture_expert_sel_ids_buf", torch.zeros(100, dtype=torch.int64))
    gate.register_buffer("_capture_expert_sel_weights_buf", torch.zeros(100, dtype=torch.float32))

    topk_ids = torch.tensor([[2, 5], [2, 7], [5, 7]], dtype=torch.int64)
    topk_weights = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]])

    cgc.capture_expert_selection(gate, topk_ids, topk_weights)

    assert gate._capture_expert_sel_freq[2].item() == 2.0
    assert gate._capture_expert_sel_freq[5].item() == 2.0
    assert gate._capture_expert_sel_freq[7].item() == 2.0
    assert gate._capture_expert_sel_freq[0].item() == 0.0
    assert gate._capture_expert_sel_count.item() == 3

    expected_wfreq_2 = 0.6 + 0.7
    expected_wfreq_5 = 0.4 + 0.5
    expected_wfreq_7 = 0.3 + 0.5
    assert abs(gate._capture_expert_sel_wfreq[2].item() - expected_wfreq_2) < 1e-5
    assert abs(gate._capture_expert_sel_wfreq[5].item() - expected_wfreq_5) < 1e-5
    assert abs(gate._capture_expert_sel_wfreq[7].item() - expected_wfreq_7) < 1e-5

"""Shared fixtures for capture/intervention unit tests."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

_SGLANG_ROOT = Path(__file__).resolve().parents[2] / "python"
_CAPTURE_PKG = _SGLANG_ROOT / "sglang" / "srt" / "capture"


def _ensure_parent_packages():
    """Register stub parent packages so submodule imports resolve."""
    import types
    for name in ("sglang", "sglang.srt", "sglang.srt.capture"):
        path = [str(_SGLANG_ROOT / name.replace(".", "/"))]
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = path
            pkg.__package__ = name
            sys.modules[name] = pkg
        elif not hasattr(sys.modules[name], "__path__"):
            # A collection-time stub without __path__ would block every submodule import.
            sys.modules[name].__path__ = path


def _load_capture_module(filename: str):
    """Load a module from sglang/srt/capture/ without triggering sglang.__init__."""
    _ensure_parent_packages()
    filepath = _CAPTURE_PKG / filename
    mod_name = f"sglang.srt.capture.{filepath.stem}"
    cached = sys.modules.get(mod_name)
    # Some test files stub capture modules at collection time (no __file__); load the real one.
    if cached is not None and getattr(cached, "__file__", None) is not None:
        return cached
    spec = importlib.util.spec_from_file_location(mod_name, filepath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        # Never leave a half-initialised module cached for the next caller.
        sys.modules.pop(mod_name, None)
        raise
    return mod


@pytest.fixture
def deepseek_config():
    return SimpleNamespace(
        hidden_size=7168,
        n_routed_experts=256,
        kv_lora_rank=512,
        num_experts_per_tok=6,
        num_hidden_layers=61,
        n_shared_experts=2,
        rms_norm_eps=1e-6,
        num_attention_heads=128,
        head_dim=192,
    )


@pytest.fixture
def qwen3_config():
    return SimpleNamespace(
        hidden_size=4096,
        num_experts=128,
        num_experts_per_tok=8,
        num_hidden_layers=94,
    )


@pytest.fixture
def glm_config():
    return SimpleNamespace(
        hidden_size=5120,
        n_routed_experts=64,
        kv_lora_rank=0,
        num_experts_per_tok=6,
        num_hidden_layers=78,
        n_shared_experts=1,
    )


@pytest.fixture
def glm_dsa_config():
    return SimpleNamespace(
        hidden_size=7168,
        n_routed_experts=256,
        kv_lora_rank=512,
        num_experts_per_tok=6,
        num_hidden_layers=61,
        n_shared_experts=2,
    )


@pytest.fixture
def empty_config():
    return SimpleNamespace()


def _make_mock_gate():
    gate = nn.Module()
    gate.register_parameter("weight", nn.Parameter(torch.zeros(1)))
    return gate


def _make_mock_layer(mlp_class_name="DeepseekV2MoE", has_shared_experts=False, has_attn=True):
    layer = nn.Module()

    mlp_type = type(mlp_class_name, (nn.Module,), {})
    mlp = mlp_type()
    mlp.gate = _make_mock_gate()
    if has_shared_experts:
        mlp.shared_experts = nn.Module()

    layer.mlp = mlp

    if has_attn:
        layer.self_attn = nn.Module()

    layer.register_parameter("_dummy", nn.Parameter(torch.zeros(1)))
    return layer


def _make_mock_model(config, n_layers, mlp_class_name="DeepseekV2MoE",
                     has_shared_experts=False, has_attn=True):
    """Build a mock model with config and layer structure matching SGLang conventions."""
    model_inner = nn.Module()
    layers = nn.ModuleList([
        _make_mock_layer(mlp_class_name, has_shared_experts, has_attn)
        for _ in range(n_layers)
    ])
    model_inner.layers = layers

    model = nn.Module()
    model.model = model_inner
    model.config = config
    model.lm_head = nn.Linear(getattr(config, "hidden_size", 4096), 1000, bias=False)
    return model

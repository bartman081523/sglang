"""Direct intervention buffer writes — skip the watcher's 2s poll cycle.

All writes use .fill_() and index assignment on pre-allocated registered buffers.
CUDA-graph-safe: no reallocation, fixed GPU addresses. Thread-safe via the
watcher's serialization lock.
"""

from __future__ import annotations

import torch.nn as nn

from sglang.srt.capture.intervention_watcher import (
    _lock,
    _recompute_gate_composites,
)


def _get_layers(model: nn.Module) -> list[nn.Module]:
    model_inner = getattr(model, "model", model)
    return list(model_inner.layers)


def set_residual_alphas(
    model: nn.Module,
    layer_alphas: dict[int, float],
    slot: int = 0,
) -> None:
    """Set per-layer residual alphas directly on model buffers."""
    layers = _get_layers(model)
    with _lock:
        for i, alpha in layer_alphas.items():
            if i >= len(layers):
                continue
            layer = layers[i]
            if not hasattr(layer, "_residual_alphas"):
                continue
            layer._residual_alphas[slot] = alpha


def set_pre_attn_alphas(
    model: nn.Module,
    layer_alphas: dict[int, float],
) -> None:
    """Set per-layer pre_attn alphas directly."""
    layers = _get_layers(model)
    with _lock:
        for i, alpha in layer_alphas.items():
            if i >= len(layers):
                continue
            layer = layers[i]
            if not hasattr(layer, "_pre_attn_alpha"):
                continue
            layer._pre_attn_alpha.fill_(alpha)


def set_shared_expert_alphas(
    model: nn.Module,
    layer_alphas: dict[int, float],
) -> None:
    """Set per-layer shared expert alphas directly."""
    layers = _get_layers(model)
    with _lock:
        for i, alpha in layer_alphas.items():
            if i >= len(layers):
                continue
            moe = getattr(layers[i], "mlp", None)
            if moe is None or not hasattr(moe, "_shared_expert_alpha"):
                continue
            moe._shared_expert_alpha.fill_(alpha)


def set_gate_offset_alphas(
    model: nn.Module,
    layer_alphas: dict[int, float],
    slot: int = 0,
) -> None:
    """Set per-layer gate offset alphas directly. Recomputes composites."""
    layers = _get_layers(model)
    with _lock:
        for i, alpha in layer_alphas.items():
            if i >= len(layers):
                continue
            gate = getattr(getattr(layers[i], "mlp", None), "gate", None)
            if gate is None or not hasattr(gate, "_gate_offset_alphas"):
                continue
            gate._gate_offset_alphas[slot] = alpha
        _recompute_gate_composites(layers, set(layer_alphas.keys()))


def zero_all_interventions(model: nn.Module) -> None:
    """Reset all intervention buffers to no-op."""
    layers = _get_layers(model)
    with _lock:
        for layer in layers:
            if hasattr(layer, "_residual_alphas"):
                layer._residual_alphas.zero_()
            if hasattr(layer, "_pre_attn_alpha"):
                layer._pre_attn_alpha.zero_()
            gate = getattr(getattr(layer, "mlp", None), "gate", None)
            if gate is not None:
                if hasattr(gate, "_gate_offset_alphas"):
                    gate._gate_offset_alphas.zero_()
                if hasattr(gate, "_gate_offset_composite"):
                    gate._gate_offset_composite.zero_()
                if hasattr(gate, "_logit_floor"):
                    gate._logit_floor.fill_(float("-inf"))
            moe = getattr(layer, "mlp", None)
            if moe is not None and hasattr(moe, "_shared_expert_alpha"):
                moe._shared_expert_alpha.zero_()

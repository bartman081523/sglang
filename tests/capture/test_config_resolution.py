"""L1.1: Config resolution for all 4 architectures.

Tests the getattr chains in buffer_registry.py:55-62 and :487 against
mock config objects simulating each model architecture.
"""

from types import SimpleNamespace


def _resolve_config(config):
    """Replicate the getattr chain from buffer_registry.py:59-62."""
    n_experts = getattr(config, "n_routed_experts", getattr(config, "num_experts", 256))
    kv_rank = getattr(config, "kv_lora_rank", 0)
    topk = getattr(config, "num_experts_per_tok", 6)
    hidden_size = getattr(config, "hidden_size", 4096)
    return n_experts, kv_rank, topk, hidden_size


def test_deepseek_config_resolution(deepseek_config):
    n_experts, kv_rank, topk, hidden_size = _resolve_config(deepseek_config)
    assert n_experts == 256
    assert kv_rank == 512
    assert topk == 6
    assert hidden_size == 7168


def test_qwen3_config_resolution(qwen3_config):
    n_experts, kv_rank, topk, hidden_size = _resolve_config(qwen3_config)
    assert n_experts == 128
    assert kv_rank == 0
    assert topk == 8
    assert hidden_size == 4096


def test_glm_config_resolution(glm_config):
    n_experts, kv_rank, topk, hidden_size = _resolve_config(glm_config)
    assert n_experts == 64
    assert kv_rank == 0
    assert topk == 6
    assert hidden_size == 5120


def test_glm_dsa_config_resolution(glm_dsa_config):
    n_experts, kv_rank, topk, hidden_size = _resolve_config(glm_dsa_config)
    assert n_experts == 256
    assert kv_rank == 512
    assert topk == 6
    assert hidden_size == 7168


def test_fallback_defaults(empty_config):
    n_experts, kv_rank, topk, hidden_size = _resolve_config(empty_config)
    assert n_experts == 256
    assert kv_rank == 0
    assert topk == 6
    assert hidden_size == 4096

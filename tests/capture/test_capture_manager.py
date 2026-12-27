"""L1.3: Capture manager _kv_rank default regression.

Regression test for the bug at capture_manager.py:26 where the module-level
_kv_rank default was 1024 instead of 0.
"""

from conftest import _load_capture_module, _make_mock_model


def test_kv_rank_default_is_zero():
    cm = _load_capture_module("capture_manager.py")
    assert cm._kv_rank == 0


def test_init_flush_sets_kv_rank_from_config(deepseek_config):
    cm = _load_capture_module("capture_manager.py")

    model = _make_mock_model(deepseek_config, n_layers=3, mlp_class_name="DeepseekV2MoE")
    cfg = {"residual_stream_layers": [], "output_dir": "/tmp/test_capture"}

    old_kv = cm._kv_rank
    try:
        cm.init_flush_system(model, cfg)
        assert cm._kv_rank == 512
    finally:
        cm._kv_rank = old_kv
        cm._model = None
        if cm._writer_thread is not None:
            cm._writer_thread = None


def test_init_flush_kv_rank_absent(qwen3_config):
    cm = _load_capture_module("capture_manager.py")

    model = _make_mock_model(qwen3_config, n_layers=3, mlp_class_name="Qwen3MoeSparseMoeBlock")
    cfg = {"residual_stream_layers": [], "output_dir": "/tmp/test_capture"}

    old_kv = cm._kv_rank
    try:
        cm.init_flush_system(model, cfg)
        assert cm._kv_rank == 0
    finally:
        cm._kv_rank = old_kv
        cm._model = None
        if cm._writer_thread is not None:
            cm._writer_thread = None

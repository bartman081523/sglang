"""An intervention control config that fails to initialise must abort startup (BUG-180).

The intervention init block in ModelRunner used to log every failure as "[intervention] Init
failed (non-fatal)" and serve with interventions silently OFF, even when the control file asked
for them (e.g. a CaptureConfigError from validate_intervention_config). With a control config
present, startup must now fail; with no config, or a disabled one, startup proceeds as before.
"""

import ast
import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from conftest import _load_capture_module, _make_mock_model

_SRT = Path(__file__).resolve().parents[2] / "python" / "sglang" / "srt"


def _modules():
    """config + a private buffer_registry (other test modules replace it in sys.modules)."""
    dp_attn = MagicMock()
    dp_attn.get_attention_tp_size = MagicMock(return_value=1)
    sys.modules.setdefault("sglang.srt.layers.dp_attention", dp_attn)
    ctx = MagicMock()
    ctx.get_parallel = MagicMock(return_value=types.SimpleNamespace(attn_tp_size=1, attn_dp_size=1))
    # No prefill or tail graphs: the shared scratch is sized from decode rows only.
    ctx.get_exec = MagicMock(return_value=types.SimpleNamespace(graph=types.SimpleNamespace(cuda_graph_config=None)))
    sys.modules.setdefault("sglang.srt.runtime_context", ctx)
    if "sglang.srt.layers" not in sys.modules:
        pkg = types.ModuleType("sglang.srt.layers")
        pkg.__path__ = []
        sys.modules["sglang.srt.layers"] = pkg
    cfg = _load_capture_module("config.py")
    for dep in ("intervention.py", "intervention_watcher.py"):
        _load_capture_module(dep)
    spec = importlib.util.spec_from_file_location("_bug180_buffer_registry", _SRT / "capture" / "buffer_registry.py")
    br = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(br)
    return cfg, br


def _startup(cfg, br, model, control_path):
    """The ModelRunner intervention-init decision (see test_model_runner_delegates)."""
    try:
        return br.register_intervention_buffers(model, control_path=control_path)
    except Exception as e:
        if isinstance(e, cfg.InterventionRuntimeError):
            raise
        cfg.raise_if_intervention_configured(e, control_path=control_path)
        return "non-fatal"


def _write(tmp_path, content):
    p = tmp_path / "intervention_control.json"
    p.write_text(content if isinstance(content, str) else json.dumps(content))
    return p


def test_invalid_config_aborts_startup(tmp_path, deepseek_config):
    cfg, br = _modules()
    path = _write(tmp_path, {"enabled": True, "layers": ["not-an-int"]})
    with pytest.raises(cfg.InterventionInitError, match="refusing to serve with interventions off") as ei:
        _startup(cfg, br, _make_mock_model(deepseek_config, n_layers=2), path)
    assert isinstance(ei.value, cfg.CaptureConfigError)
    assert isinstance(ei.value.__cause__, cfg.CaptureConfigError)
    assert "layers" in str(ei.value) and str(path) in str(ei.value)


def test_unparseable_config_aborts_startup(tmp_path, deepseek_config):
    cfg, br = _modules()
    path = _write(tmp_path, "{not json")
    with pytest.raises(cfg.InterventionInitError):
        _startup(cfg, br, _make_mock_model(deepseek_config, n_layers=2), path)


def test_absent_config_starts(tmp_path, deepseek_config):
    cfg, br = _modules()
    assert _startup(cfg, br, _make_mock_model(deepseek_config, n_layers=2), tmp_path / "missing.json") is None


def test_disabled_config_starts(tmp_path, deepseek_config):
    cfg, br = _modules()
    path = _write(tmp_path, {"enabled": False, "layers": ["not-an-int"]})
    assert _startup(cfg, br, _make_mock_model(deepseek_config, n_layers=2), path) is None


def test_valid_config_starts(tmp_path, deepseek_config):
    cfg, br = _modules()
    model = _make_mock_model(deepseek_config, n_layers=2)
    out = _startup(cfg, br, model, _write(tmp_path, {"enabled": True}))
    assert isinstance(out, dict) and out["enabled"] is True
    assert hasattr(model.model.layers[0].mlp.gate, "_gate_offset_dirs_p")


def test_failure_without_control_config_stays_non_fatal(tmp_path):
    cfg, _ = _modules()
    assert cfg.raise_if_intervention_configured(RuntimeError("boom"), control_path=tmp_path / "missing.json") is None


def test_runtime_guard_error_passes_through_unwrapped(tmp_path):
    cfg, _ = _modules()
    err = cfg.InterventionRuntimeError("prefill graphs")
    with pytest.raises(cfg.InterventionRuntimeError) as ei:
        cfg.raise_if_intervention_configured(err, control_path=_write(tmp_path, {"enabled": True}))
    assert ei.value is err


def test_default_path_is_the_file_register_reads(tmp_path, monkeypatch):
    cfg, br = _modules()
    if hasattr(cfg, "intervention_control_path"):
        path = _write(tmp_path, {"enabled": True})
        monkeypatch.setenv(cfg.INTERVENTION_CONTROL_ENV, str(path))
        assert cfg.intervention_control_path() == path
        with pytest.raises(cfg.InterventionInitError):
            cfg.raise_if_intervention_configured(RuntimeError("boom"))
    else:
        assert cfg.DEFAULT_INTERVENTION_CONTROL_PATH == br.DEFAULT_INTERVENTION_PATH


def test_model_runner_delegates():
    src = (_SRT / "model_executor" / "model_runner.py").read_text()
    start = src.index("# Intervention system: register")
    block = src[start:src.index("[intervention] Init failed (non-fatal)", start)]
    handler = block[block.index("except Exception as _e:"):]
    assert handler.index("isinstance(_e, InterventionRuntimeError)") < handler.index(
        "raise_if_intervention_configured(_e)"
    )
    ast.parse(src)

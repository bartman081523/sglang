"""Interventions must refuse to start with prefill CUDA graphs on.

Prefill graphs bake intervention profile 0 into every captured bucket and cannot use the
BUG-151 allocating fallback, so with them on, named profiles were never applied to prefill.
The server must fail at startup instead of serving that.
"""

import ast
from pathlib import Path

import pytest

from conftest import _load_capture_module

_SRT = Path(__file__).resolve().parents[2] / "python" / "sglang" / "srt"


@pytest.mark.parametrize("backend", ["breakable", "full", "tc_piecewise"])
def test_prefill_graphs_refused(backend):
    cfg = _load_capture_module("config.py")
    with pytest.raises(cfg.InterventionRuntimeError, match="cuda-graph-backend-prefill disabled"):
        cfg.validate_intervention_runtime(prefill_graph_backend=backend)


@pytest.mark.parametrize("backend", [None, "disabled"])
def test_eager_prefill_accepted(backend):
    cfg = _load_capture_module("config.py")
    cfg.validate_intervention_runtime(prefill_graph_backend=backend)


def test_guard_is_fatal_in_model_runner():
    """The intervention init block swallows other errors as non-fatal; the guard must be
    called before the watcher starts and its error must propagate."""
    cfg = _load_capture_module("config.py")
    assert issubclass(cfg.InterventionRuntimeError, cfg.CaptureConfigError)
    src = (_SRT / "model_executor" / "model_runner.py").read_text()
    start = src.index("# Intervention system: register")
    block = src[start:src.index("[intervention] Init failed (non-fatal)", start)]
    assert block.index("validate_intervention_runtime(") < block.index("start_watcher(self.model)")
    assert "isinstance(_e, InterventionRuntimeError)" in block and "raise" in block
    ast.parse(src)

"""Interventions must refuse to start while DeepSeek-V4 decoder replay-tail graphs are on (BUG-182).

The replay tail captures row-bucket CUDA graphs of the late layers lazily, mid-serving, on the
first long prefill, outside the prefill graph backend; inside that capture the intervention
cannot run (it crashed the server at the first > 8192-token prompt on V4.1).
"""

import ast
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch.nn as nn

from conftest import _load_capture_module

_SRT = Path(__file__).resolve().parents[2] / "python" / "sglang" / "srt"
_ENV = "SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS"


def _buffer_registry():
    """A private buffer_registry (other test modules replace it in sys.modules)."""
    dp_attn = MagicMock()
    dp_attn.get_attention_tp_size = MagicMock(return_value=1)
    sys.modules.setdefault("sglang.srt.layers.dp_attention", dp_attn)
    ctx = MagicMock()
    ctx.get_parallel = MagicMock(return_value=types.SimpleNamespace(attn_tp_size=1, attn_dp_size=1))
    # No prefill or tail graphs: the shared scratch is sized from decode rows only (GCI merge).
    ctx.get_exec = MagicMock(return_value=types.SimpleNamespace(graph=types.SimpleNamespace(cuda_graph_config=None)))
    sys.modules.setdefault("sglang.srt.runtime_context", ctx)
    if "sglang.srt.layers" not in sys.modules:
        pkg = types.ModuleType("sglang.srt.layers")
        pkg.__path__ = []
        sys.modules["sglang.srt.layers"] = pkg
    for dep in ("config.py", "intervention.py", "intervention_watcher.py"):
        _load_capture_module(dep)
    spec = importlib.util.spec_from_file_location("_bug182_buffer_registry", _SRT / "capture" / "buffer_registry.py")
    br = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(br)
    return br


@pytest.mark.parametrize("backend", [None, "disabled"])
def test_tail_graphs_refused_with_eager_prefill(backend):
    cfg = _load_capture_module("config.py")
    with pytest.raises(cfg.InterventionRuntimeError, match=f"{_ENV}=0"):
        cfg.validate_intervention_runtime(prefill_graph_backend=backend, decoder_tail_graph_active=True)


@pytest.mark.parametrize("backend", [None, "disabled"])
def test_no_tail_graphs_accepted(backend):
    cfg = _load_capture_module("config.py")
    cfg.validate_intervention_runtime(prefill_graph_backend=backend, decoder_tail_graph_active=False)


def _causal_lm(tail):
    inner = nn.Module()
    inner.decoder_replay_tail = tail
    outer = nn.Module()
    outer.model = inner
    return outer


def test_tail_detected_on_v4_model_shape():
    br = _buffer_registry()
    assert br.decoder_replay_tail_active(_causal_lm(object())) is True
    assert br.decoder_replay_tail_active(_causal_lm(None)) is False


def test_models_without_a_tail_are_not_refused():
    """GLM / DeepseekV2-family models have no decoder_replay_tail attribute at all."""
    br = _buffer_registry()
    outer = nn.Module()
    outer.model = nn.Module()
    assert br.decoder_replay_tail_active(outer) is False
    assert br.decoder_replay_tail_active(nn.Module()) is False


def test_remedy_disables_the_tail():
    """The error's remedy is only right if MAX_ROWS=0 makes maybe_create return None, and the
    helper is only right if DeepseekV4Model stores the tail under that attribute."""
    tail = ast.parse((_SRT / "models" / "deepseek_v4_replay_tail.py").read_text())
    create = next(
        n for n in ast.walk(tail) if isinstance(n, ast.FunctionDef) and n.name == "maybe_create"
    )
    src = ast.unparse(create)
    assert f"envs.{_ENV}.get()" in src and "max_rows > 0" in src and "return None" in src
    model_src = (_SRT / "models" / "deepseek_v4.py").read_text()
    assert "self.decoder_replay_tail = DecoderReplayTail.maybe_create(self)" in model_src


def test_model_runner_passes_the_tail_state():
    src = (_SRT / "model_executor" / "model_runner.py").read_text()
    start = src.index("# Intervention system: register")
    block = src[start:src.index("[intervention] Init failed (non-fatal)", start)]
    call = block[block.index("validate_intervention_runtime("):]
    assert call.index("decoder_tail_graph_active=decoder_replay_tail_active(self.model)") < call.index(
        "start_watcher(self.model)"
    )
    ast.parse(src)

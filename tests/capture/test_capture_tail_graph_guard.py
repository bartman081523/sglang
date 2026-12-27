"""Capture must refuse to start while DeepSeek-V4 decoder replay-tail graphs are on (BUG-185).

Once the tail arms on the first long prefill, the late layers run from graphs captured
mid-serving, where the capture hooks skip; late-layer captures would then be silently empty.
"""

import ast
from pathlib import Path

import pytest

from conftest import _load_capture_module

_SRT = Path(__file__).resolve().parents[2] / "python" / "sglang" / "srt"
_ENV = "SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS"
_OK = dict(
    prefill_graph_backend="disabled",
    attn_dp_size=1,
    input_scattered=False,
    disable_radix_cache=True,
    max_running_requests=1,
)


@pytest.mark.parametrize("parallel", [True, False])
def test_tail_graphs_refused(parallel):
    cfg = _load_capture_module("config.py")
    with pytest.raises(cfg.CaptureConfigError, match=f"{_ENV}=0"):
        cfg.validate_capture_runtime({"parallel_capture": parallel}, **_OK, decoder_tail_graph_active=True)


@pytest.mark.parametrize("parallel", [True, False])
def test_no_tail_graphs_accepted(parallel):
    cfg = _load_capture_module("config.py")
    assert cfg.validate_capture_runtime({"parallel_capture": parallel}, **_OK, decoder_tail_graph_active=False) == []


def test_tail_error_is_combined_with_other_errors():
    cfg = _load_capture_module("config.py")
    with pytest.raises(cfg.CaptureConfigError) as ei:
        cfg.validate_capture_runtime(
            {"parallel_capture": True}, **{**_OK, "attn_dp_size": 2}, decoder_tail_graph_active=True
        )
    assert "attn_dp_size" in str(ei.value) and f"{_ENV}=0" in str(ei.value)


def test_model_runner_passes_the_tail_state_and_error_is_fatal():
    src = (_SRT / "model_executor" / "model_runner.py").read_text()
    start = src.index("# Capture system: register buffers")
    block = src[start:src.index("[capture] Init failed (non-fatal)", start)]
    call = block[block.index("validate_capture_runtime("):]
    assert call.index("decoder_tail_graph_active=decoder_replay_tail_active(self.model)") < call.index(
        "init_flush_system(self.model, _capture_cfg)"
    )
    # CaptureConfigError is a ValueError; the block re-raises those instead of logging non-fatal.
    cfg = _load_capture_module("config.py")
    assert issubclass(cfg.CaptureConfigError, ValueError)
    assert "except (RuntimeError, ValueError):\n            raise" in block
    ast.parse(src)

"""Graph-compatible interventions: prefill graphs are allowed only in graph mode, graph mode refuses
the settings its device-side profile and shared scratch do not cover, and the V4 tail stays refused.

Without graph mode a captured graph bakes in the capture-time profile (BUG-178), so the
BUG-177/BUG-182 refusals must stay; capture (not interventions) stays eager-only in any mode.
"""

import ast
import inspect
from enum import Enum
from pathlib import Path

import pytest

from conftest import _load_capture_module

_SRT = Path(__file__).resolve().parents[2] / "python" / "sglang" / "srt"
_GCI = "SGLANG_ENABLE_INTERVENTION_GRAPHS"


class _Disagg(Enum):
    NULL = "null"
    PREFILL = "prefill"


def _cfg():
    return _load_capture_module("config.py")


@pytest.mark.parametrize("backend", ["breakable", "full", "tc_piecewise"])
def test_prefill_graphs_refused_without_graph_mode(backend):
    cfg = _cfg()
    with pytest.raises(cfg.InterventionRuntimeError, match="cuda-graph-backend-prefill disabled") as ei:
        cfg.validate_intervention_runtime(prefill_graph_backend=backend)
    assert _GCI in str(ei.value)


@pytest.mark.parametrize("backend", [None, "disabled", "breakable", "full", "tc_piecewise"])
def test_graph_mode_allows_prefill_graphs(backend):
    _cfg().validate_intervention_runtime(prefill_graph_backend=backend, graph_mode=True)


@pytest.mark.parametrize("graph_mode", [False, True])
def test_tail_refused_in_every_mode(graph_mode):
    """Graph mode is not validated inside the DeepSeek-V4 replay tail; V4.1 runs with it off."""
    cfg = _cfg()
    with pytest.raises(cfg.InterventionRuntimeError, match="SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=0"):
        cfg.validate_intervention_runtime(
            prefill_graph_backend="disabled", decoder_tail_graph_active=True, graph_mode=graph_mode
        )


@pytest.mark.parametrize(
    "kw, needle",
    [
        ({"speculative_algorithm": "EAGLE"}, "speculative decoding"),
        ({"attn_dp_size": 2}, "DP attention"),
        ({"disaggregation_mode": "decode"}, "PD disaggregation"),
        ({"disaggregation_mode": _Disagg.PREFILL}, "PD disaggregation (mode=prefill)"),
        ({"two_batch_overlap": True}, "two-batch overlap"),
    ],
)
def test_graph_mode_refuses_uncovered_settings(kw, needle):
    cfg = _cfg()
    with pytest.raises(cfg.InterventionRuntimeError, match=_GCI) as ei:
        cfg.validate_intervention_runtime(prefill_graph_backend="breakable", graph_mode=True, **kw)
    assert needle in str(ei.value)


def test_graph_mode_lists_every_conflict():
    cfg = _cfg()
    with pytest.raises(cfg.InterventionRuntimeError) as ei:
        cfg.validate_intervention_runtime(
            prefill_graph_backend="full",
            graph_mode=True,
            speculative_algorithm="EAGLE",
            attn_dp_size=2,
            disaggregation_mode="prefill",
            two_batch_overlap=True,
        )
    msg = str(ei.value)
    for needle in ("speculative decoding", "DP attention", "PD disaggregation", "two-batch overlap"):
        assert needle in msg


class _Spec(Enum):
    NONE = "none"
    EAGLE = "eagle"


@pytest.mark.parametrize("spec", [None, "NONE", "none", _Spec.NONE])
def test_graph_mode_accepts_speculative_off(spec):
    """Upstream spells "off" as None or "NONE"; neither may refuse a graph-mode launch."""
    _cfg().validate_intervention_runtime(prefill_graph_backend="full", graph_mode=True, speculative_algorithm=spec)


def test_graph_mode_refuses_speculative_enum():
    cfg = _cfg()
    with pytest.raises(cfg.InterventionRuntimeError, match="speculative decoding \\(EAGLE\\)"):
        cfg.validate_intervention_runtime(prefill_graph_backend="full", graph_mode=True, speculative_algorithm=_Spec.EAGLE)


@pytest.mark.parametrize("mode", [None, "null", _Disagg.NULL])
def test_graph_mode_accepts_no_disaggregation(mode):
    _cfg().validate_intervention_runtime(prefill_graph_backend="full", graph_mode=True, disaggregation_mode=mode)


def test_conflicts_ignored_without_graph_mode():
    """Eager servers keep today's behaviour; the new refusals apply to graph mode only."""
    _cfg().validate_intervention_runtime(
        prefill_graph_backend="disabled", speculative_algorithm="EAGLE", attn_dp_size=2, two_batch_overlap=True
    )


def test_capture_guard_has_no_graph_mode():
    """Capture is not graph-compatible; its refusals (BUG-185 included) apply in every mode."""
    cfg = _cfg()
    if "validate_capture_runtime" not in vars(cfg):
        pytest.skip("this line has no capture runtime guard (capture v2 not merged)")
    assert "graph_mode" not in inspect.signature(cfg.validate_capture_runtime).parameters
    ok = dict(attn_dp_size=1, input_scattered=False, disable_radix_cache=True, max_running_requests=1)
    with pytest.raises(cfg.CaptureConfigError, match="cuda-graph-backend-prefill"):
        cfg.validate_capture_runtime({"parallel_capture": True}, prefill_graph_backend="full", **ok)


def test_env_flag_defaults_off():
    src = (_SRT / "environ.py").read_text()
    assert f"{_GCI} = EnvBool(False)" in src


def test_model_runner_passes_every_setting():
    src = (_SRT / "model_executor" / "model_runner.py").read_text()
    start = src.index("# Intervention system: register")
    block = src[start:src.index("[intervention] Init failed (non-fatal)", start)]
    call = block[block.index("validate_intervention_runtime("):block.index("start_watcher(self.model)")]
    for kw in (
        f"graph_mode=envs.{_GCI}.get()",
        "speculative_algorithm=get_spec().speculative_algorithm",
        "attn_dp_size=get_parallel().attn_dp_size",
        "disaggregation_mode=get_disagg().disaggregation_mode",
        "two_batch_overlap=get_exec().overlap.enable_two_batch_overlap",
    ):
        assert kw in call, kw
    ast.parse(src)


def test_forward_raw_writes_the_profile_before_any_dispatch():
    """Graph replays run no Python; the device profile must be written before every replay path."""
    src = (_SRT / "model_executor" / "model_runner.py").read_text()
    body = src[src.index("    def _forward_raw("):]
    body = body[:body.index("\n    def ", 10)]
    call = body.index("set_forward_profile(forward_batch.intervention_profile_idx)")
    for dispatch in (
        "self.decode_cuda_graph_runner.execute(",
        "self.prefill_cuda_graph_runner.execute(",
        "self.eager_runner.execute(",
        'getattr(self.model, "prepare_for_forward", None)',
    ):
        assert call < body.index(dispatch), dispatch


def test_dual_stream_shared_expert_is_joined_before_the_layer_returns():
    """The shared-expert hook's scratch is one set for every layer (and the profile buffer is
    rewritten by the next forward); both are safe only while the alt stream forks after main
    and main joins it before the layer's output is used."""
    src = (_SRT / "models" / "deepseek_v2.py").read_text()
    body = src[src.index("    def forward_normal_dual_stream("):]
    body = body[:body.index("\n    def ", 10)]
    order = [
        "self.alt_stream.wait_stream(current_stream)",
        "with torch.cuda.stream(self.alt_stream):",
        "self._forward_shared_experts(",
        "current_stream.wait_stream(self.alt_stream)",
    ]
    pos = [body.index(s) for s in order]
    assert pos == sorted(pos), dict(zip(order, pos))

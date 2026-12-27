"""BUG-151: residual-type interventions must apply to every forward, whatever its row count.

The intervention scratch held max_batch_size (256) rows and larger forwards (any long or
batched prefill) returned hidden_states unmodified. Eager forwards beyond the scratch now
use allocating temporaries with bitwise-identical math; graph shapes beyond it are errors.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

_SRT = Path(__file__).resolve().parents[2] / "python" / "sglang" / "srt"
HIDDEN, PROFILES = 32, 2
HOOKS = (
    "apply_residual_direction",
    "apply_pre_attn_direction",
    "apply_post_layer_direction",
    "apply_shared_expert_intervention",
)


def _iv():
    # Load privately: other test modules install an intervention stub at collection time.
    spec = importlib.util.spec_from_file_location("_bug151_intervention", _SRT / "capture" / "intervention.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _module(iv, rows, *, alpha, seed=0):
    """A layer/MoE stand-in carrying the buffers register_intervention_buffers creates."""
    g = torch.Generator().manual_seed(seed)
    d = iv.MAX_DIRS
    m = torch.nn.Module()
    dirs = torch.randn(PROFILES, d, HIDDEN, generator=g)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    alphas = torch.zeros(PROFILES, d)
    alphas[:, :3] = alpha
    one_dir = dirs[:, 0, :].contiguous()
    m._residual_dirs_p, m._residual_alphas_p = dirs, alphas
    m._post_layer_dirs_p, m._post_layer_alphas_p = dirs.clone(), alphas.clone()
    m._pre_attn_direction_p, m._pre_attn_alpha_p = one_dir, torch.full((PROFILES,), float(alpha))
    m._shared_expert_direction_p, m._shared_expert_alpha_p = one_dir.clone(), torch.full((PROFILES,), float(alpha))
    m._residual_hs_f32 = torch.zeros(rows, HIDDEN)
    m._residual_projs = torch.zeros(rows, d)
    m._residual_correction = torch.zeros(rows, HIDDEN)
    m._pre_attn_proj = torch.zeros(rows)
    m._shared_expert_hs_f32 = torch.zeros(rows, HIDDEN)
    m._shared_expert_proj = torch.zeros(rows)
    m._shared_expert_out = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16)
    return m


def _fb(profile):
    return types.SimpleNamespace(intervention_profile_idx=profile)


def _hidden(n, seed=1):
    return torch.randn(n, HIDDEN, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


def _apply(iv, fn, m, hs, profile=1):
    """Run one hook; returns the tensor the model continues with."""
    return getattr(iv, fn)(m, hs, _fb(profile))


def _reference(fn, m, hs, profile=1):
    """Closed-form result in float32 (what the hook computes, independent of buffer layout)."""
    h = hs.float()
    if fn in ("apply_residual_direction", "apply_post_layer_direction"):
        prefix = "_residual" if fn == "apply_residual_direction" else "_post_layer"
        dirs = getattr(m, f"{prefix}_dirs_p")[profile]
        alphas = getattr(m, f"{prefix}_alphas_p")[profile]
        return (h - ((h @ dirs.T) * alphas) @ dirs).to(torch.bfloat16)
    if fn == "apply_pre_attn_direction":
        d, a = m._pre_attn_direction_p[profile], m._pre_attn_alpha_p[profile]
    else:
        d, a = m._shared_expert_direction_p[profile], m._shared_expert_alpha_p[profile]
    return (h - torch.outer((h @ d) * a, d)).to(torch.bfloat16)


@pytest.mark.parametrize("fn", HOOKS)
@pytest.mark.parametrize("n", [300, 3000, 9000])
def test_large_forwards_get_the_intervention(fn, n):
    """Forwards of 300/3000/9000 rows against a 256-row scratch are intervened, not skipped."""
    iv = _iv()
    m = _module(iv, rows=256, alpha=0.75)
    hs = _hidden(n)
    expected = _reference(fn, m, hs)
    out = _apply(iv, fn, m, hs.clone())
    assert not torch.equal(out, hs), "intervention was not applied"
    torch.testing.assert_close(out.float(), expected.float(), rtol=0, atol=2e-2)
    assert iv.fallback_counts == {fn: 1}
    assert iv.overflow_counts == {}


@pytest.mark.parametrize("fn", HOOKS)
def test_fallback_is_bitwise_identical_to_scratch(fn):
    """The same forward through the fallback (tiny scratch) and through the scratch path
    (scratch large enough) must give bitwise-identical hidden states."""
    iv = _iv()
    hs = _hidden(300)
    via_scratch = _apply(iv, fn, _module(iv, rows=512, alpha=0.75), hs.clone())
    assert iv.fallback_counts == {}
    via_fallback = _apply(iv, fn, _module(iv, rows=4, alpha=0.75), hs.clone())
    assert iv.fallback_counts == {fn: 1}
    assert torch.equal(via_scratch, via_fallback)


@pytest.mark.parametrize("fn", HOOKS)
@pytest.mark.parametrize("rows", [512, 4])
def test_zero_alpha_is_bitwise_noop(fn, rows):
    """alpha = 0 must leave hidden states bitwise unchanged on the scratch and fallback paths
    (CUDA-graph algebraic no-op design). Holds for finite inputs; 0 * inf would give NaN."""
    iv = _iv()
    hs = _hidden(300)
    out = _apply(iv, fn, _module(iv, rows=rows, alpha=0.0), hs.clone())
    assert torch.equal(out, hs)


@pytest.mark.parametrize("fn", HOOKS)
def test_fallback_counted_exactly_when_rows_exceed_scratch(fn):
    """The fallback counter tracks exactly the forwards larger than the scratch; nothing is skipped."""
    iv = _iv()
    m = _module(iv, rows=8, alpha=0.5)
    for n in (1, 8, 9, 8, 100):
        _apply(iv, fn, m, _hidden(n))
    assert iv.fallback_counts == {fn: 2}
    assert iv.overflow_counts == {}


@pytest.mark.parametrize("fn", HOOKS)
def test_graph_capture_never_allocates_and_never_skips(fn, monkeypatch):
    """Inside CUDA graph capture the scratch path is the only path (no allocation); a graph
    shape larger than the scratch is a counted error, never a silent skip."""
    iv = _iv()
    monkeypatch.setattr(iv, "_is_capturing", lambda: True)
    m = _module(iv, rows=8, alpha=0.5)

    def no_alloc(*a, **k):
        raise AssertionError("allocation during graph capture")

    monkeypatch.setattr(iv.torch, "empty", no_alloc)
    _apply(iv, fn, m, _hidden(8))
    with pytest.raises(RuntimeError, match="exceeds"):
        _apply(iv, fn, m, _hidden(9))
    assert iv.overflow_counts == {fn: 1}
    assert iv.fallback_counts == {}


def test_scratch_rows_follow_live_parallel_state():
    """Scratch covers the largest decode-graph forward: max(config max_batch_size, req pool
    size) rows per attention-DP rank gathered. The old sizing import never resolved."""
    from unittest.mock import MagicMock

    from conftest import _load_capture_module

    stub = MagicMock()
    stub.get_parallel = MagicMock(return_value=types.SimpleNamespace(attn_tp_size=1, attn_dp_size=1))
    ctx = sys.modules.setdefault("sglang.srt.runtime_context", stub)
    for dep in ("config.py", "intervention.py", "intervention_watcher.py"):
        _load_capture_module(dep)
    # Load privately: some test modules replace buffer_registry in sys.modules.
    spec = importlib.util.spec_from_file_location("_bug151_buffer_registry", _SRT / "capture" / "buffer_registry.py")
    br = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(br)
    prev = ctx.get_parallel.return_value
    try:
        for dp, pool, want in ((1, 65, 256), (1, 1025, 1025), (2, 65, 512)):
            ctx.get_parallel.return_value = types.SimpleNamespace(attn_dp_size=dp, attn_tp_size=8)
            assert br._intervention_scratch_rows(cfg_max_batch_size=256, max_req_pool_size=pool) == want
    finally:
        ctx.get_parallel.return_value = prev


@pytest.mark.parametrize("fn", HOOKS)
def test_non_tensor_input_is_counted(fn):
    """A deferred (non-tensor) hidden state cannot be intervened; that must be counted, not silent."""
    iv = _iv()
    owed = object()
    assert _apply(iv, fn, _module(iv, rows=8, alpha=0.5), owed) is owed
    assert iv.not_tensor_counts == {fn: 1}

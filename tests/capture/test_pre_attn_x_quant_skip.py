"""The pre-attn hook must reach the attention projections whatever operand the layer boundary pre-quantized.

On Blackwell a DeepSeek-V4.1 boundary hands attention an MXFP8 copy of its input, made before the hook ran, for
forwards of <= 128 rows; the projections read x_quant when it is set, so the steering was dropped in decode.
"""

import ast
import importlib.util
import types
from pathlib import Path

import torch

_SRT = Path(__file__).resolve().parents[2] / "python" / "sglang" / "srt"
HIDDEN = 64


def _iv():
    spec = importlib.util.spec_from_file_location("_xquant_intervention", _SRT / "capture" / "intervention.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _hooked_layer(alpha):
    g = torch.Generator().manual_seed(7)
    d = torch.randn(HIDDEN, generator=g)
    m = torch.nn.Module()
    m.register_buffer("_pre_attn_direction_p", (d / d.norm()).unsqueeze(0), persistent=False)
    m.register_buffer("_pre_attn_alpha_p", torch.tensor([alpha]), persistent=False)
    m._pre_attn_direction = m._pre_attn_direction_p[0]
    m.register_buffer("_residual_hs_f32", torch.zeros(256, HIDDEN), persistent=False)
    m.register_buffer("_pre_attn_proj", torch.zeros(256), persistent=False)
    return m


def _projection(w, x, x_quant):
    # The V4.1 projections' operand rule: x_linear = x_quant if x_quant is not None else x.
    x_linear = x_quant if x_quant is not None else x
    return x_linear.float() @ w


def test_attention_x_quant_drops_the_operand_only_with_a_hook():
    iv = _iv()
    q = object()
    assert iv.attention_x_quant(_hooked_layer(1.0), q) is None
    assert iv.attention_x_quant(torch.nn.Module(), q) is q


def test_hooked_input_reaches_the_projection():
    iv = _iv()
    layer = _hooked_layer(1.0)
    fb = types.SimpleNamespace(intervention_profile_idx=0)
    w = torch.randn(HIDDEN, 16, generator=torch.Generator().manual_seed(3))
    x = torch.randn(4, HIDDEN, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
    pre_hook_copy = x.clone()  # stands in for the boundary's MXFP8 copy, quantized before the hook
    hooked = iv.apply_pre_attn_direction(layer, x.clone(), fb)
    unsteered = _projection(w, x, None)
    steered = _projection(w, hooked, None)
    assert not torch.allclose(unsteered, steered)
    # Passing the pre-hook copy through loses the steering; routing it through attention_x_quant keeps it.
    assert torch.equal(_projection(w, hooked, pre_hook_copy), unsteered)
    assert torch.equal(_projection(w, hooked, iv.attention_x_quant(layer, pre_hook_copy)), steered)


def _function(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            yield node


def _calls(fn, name):
    return [
        n for n in ast.walk(fn)
        if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) == name
    ]


def test_decoder_layer_routes_x_quant_through_the_guard():
    tree = ast.parse((_SRT / "models" / "deepseek_v4.py").read_text())
    forwards = [f for f in _function(tree, "forward") if _calls(f, "_run_boundary_attention")]
    assert forwards, "no decoder-layer forward calls _run_boundary_attention"
    for f in forwards:
        assert _calls(f, "apply_pre_attn_direction") and _calls(f, "attention_x_quant"), f.lineno


def test_tbo_prepare_applies_the_hook_and_the_guard():
    tree = ast.parse((_SRT / "models" / "deepseek_v4.py").read_text())
    sites = [
        f for f in ast.walk(tree)
        if isinstance(f, ast.FunctionDef)
        and any(
            isinstance(t, ast.Attribute) and t.attr == "attn_x_quant"
            for n in ast.walk(f) if isinstance(n, ast.Assign) for t in n.targets
        )
    ]
    assert sites, "no function assigns state.attn_x_quant"
    for f in sites:
        assert _calls(f, "apply_pre_attn_direction") and _calls(f, "attention_x_quant"), f.lineno

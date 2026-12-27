#!/usr/bin/env python3
"""CPU tests for bake_preattn_glm53_spr.py on a synthetic 3-layer FP8 checkpoint (no real weights).
  B1 happy path: rc 0; every FP8 target equals spr_core.select's chosen codes (the selection rule) / bake_bf16 (bf16)
     with the loader-normalised direction; alpha-0 layer untouched; target shards are regular files, other files
     symlinks into src; index byte-identical; SHA256SUMS verifies; report lists exactly the targets, each FP8 one
     with a qualifying chosen method; meta pins recorded
  B2 an unlisted self_attn reader of the hidden-sized input -> rc 2, --out not created
  B3 control / direction sha mismatch -> rc 2
  B4 --out already exists -> rc 2
  B5 direction normalisation = d / (||d|| + 1e-8), as the fork loader does (checked through the bf16 tensor)
  B6 an unknown key in pre_attn_intervention, or a non-zero global alpha with a partial alpha_per_layer -> rc 2
  B7 verify() flags a target shard that is a symlink (BUG-037b) and a changed untouched tensor
  B8 --report-only writes the report and no shards
  B9: a tensor with no qualifying method -> rc 3; report + meta written, NO shard and no symlink written,
     meta shards_written false, the refused tensor listed with its three candidates
  B10 record: per FP8 tensor the chosen method, all three candidates' M1/M2/M2_abs/M3/M3g/changed codes and
     qualifies flag, the coherence readout; summary method counts sum to the FP8 count; the rule constants recorded
  B11 BUG-325: each enabled non-pre_attn section -> rc 2, --out not created; all present but disabled -> accepted
  B11c BUG-325 r2: a gate_offset section without an "enabled" key (runtime default on) -> rc 2; a logit_floor section
      without one (default off) accepted; a section that is not a JSON object -> rc 2
  B12 BUG-325: a profiles-form control, and each legacy strategy_* key -> rc 2
  B13 BUG-325: top-level enabled false -> rc 2; true -> accepted
  B14 BUG-325: a non-zero alpha on a layer outside the top-level layers list -> rc 2; a covering list accepted;
      a non-list layers value refused
Run: python3 -I -B test_bake_preattn_glm53_spr.py   (exit 0 = all pass; needs torch + safetensors)
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m  # dataclasses resolve string annotations via sys.modules
    spec.loader.exec_module(m)
    return m


SPR = _load("spr_core", "spr_core.py")
TOOL = _load("bake_tool", "bake_preattn_glm53_spr.py")
fails = []
H = 256


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name}" + ("" if cond else f"  [{str(detail)[:400]}]"))
    if not cond:
        fails.append(name)


g = torch.Generator().manual_seed(7)


def fp8(rows, cols):
    w = torch.randn(rows, cols, generator=g) * 0.02
    sr, sc = -(-rows // 128), -(-cols // 128)
    scale = torch.empty(sr, sc)
    codes = torch.empty(rows, cols, dtype=SPR.FP8)
    for i in range(sr):
        for j in range(sc):
            b = w[i * 128:(i + 1) * 128, j * 128:(j + 1) * 128]
            s = float(b.abs().max()) / 448.0
            scale[i, j] = s
            codes[i * 128:(i + 1) * 128, j * 128:(j + 1) * 128] = (b / s).to(SPR.FP8)
    return codes, scale


def make_ckpt(root: Path, extra_reader=False):
    root.mkdir()
    cfg = {"hidden_size": H, "num_hidden_layers": 3,
           "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128],
                                   "activation_scheme": "dynamic"}}
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "tokenizer.json").write_text("{}")
    shards = {"model-00001-of-00002.safetensors": {}, "model-00002-of-00002.safetensors": {}}
    for layer in range(3):
        sh = shards["model-00001-of-00002.safetensors" if layer < 2 else "model-00002-of-00002.safetensors"]
        p = f"model.layers.{layer}."
        for name, rows in (("self_attn.q_a_proj.weight", 128), ("self_attn.kv_a_proj_with_mqa.weight", 128)):
            c, s = fp8(rows, H)
            sh[p + name], sh[p + name + "_scale_inv"] = c, s
        c, s = fp8(256, 512)
        sh[p + "self_attn.o_proj.weight"], sh[p + "self_attn.o_proj.weight_scale_inv"] = c, s
        c, s = fp8(128, H)
        sh[p + "mlp.gate_proj.weight"], sh[p + "mlp.gate_proj.weight_scale_inv"] = c, s
        sh[p + "input_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        if layer == 0:
            c, s = fp8(128, H)
            sh[p + "self_attn.indexer.wk.weight"], sh[p + "self_attn.indexer.wk.weight_scale_inv"] = c, s
            sh[p + "self_attn.indexer.weights_proj.weight"] = (torch.randn(32, H, generator=g) * 0.02).to(torch.bfloat16)
        if extra_reader and layer == 2:
            sh[p + "self_attn.extra_proj.weight"] = torch.zeros(64, H, dtype=torch.bfloat16)
    wm = {}
    for name, tens in shards.items():
        save_file(tens, str(root / name), metadata={"format": "pt"})
        wm.update({k: name for k in tens})
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}, sort_keys=True))
    return wm


def make_inputs(work: Path, pa=None):
    dirs = torch.randn(3, H, generator=g) * 3.0          # non-unit rows: the loader normalises
    dp = work / "dir.pt"
    torch.save(dirs, dp)
    ctl = {"pre_attn_intervention": pa or {"enabled": True, "direction_path": "/x/dir.pt",
                                           "alpha_per_layer": {"0": 1.5, "1": 0.0, "2": -0.7}}}
    cp = work / "control.json"
    cp.write_text(json.dumps(ctl))
    return cp, dp, dirs


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(src, out, cp, dp, csha=None, dsha=None, extra=()):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = TOOL.main(["--src", str(src), "--out", str(out), "--control", str(cp), "--control-sha256", csha or sha(cp),
                        "--direction", str(dp), "--direction-sha256", dsha or sha(dp), *extra])
    return rc, buf.getvalue()


with tempfile.TemporaryDirectory(prefix="bake-test-") as td:
    W = Path(td)
    src = W / "src"
    wm = make_ckpt(src)
    cp, dp, dirs = make_inputs(W)
    out = W / "out"
    rc, o = run(src, out, cp, dp)
    nd = {i: dirs[i].float() / (dirs[i].float().norm() + 1e-8) for i in range(3)}
    alphas = {0: 1.5, 2: -0.7}
    ok_t = True
    with safe_open(str(src / wm["model.layers.0.self_attn.q_a_proj.weight"]), framework="pt") as a1:
        srcA = {k: a1.get_tensor(k) for k in a1.keys()}
    with safe_open(str(src / "model-00002-of-00002.safetensors"), framework="pt") as a2:
        srcB = {k: a2.get_tensor(k) for k in a2.keys()}
    with safe_open(str(out / "model-00001-of-00002.safetensors"), framework="pt") as b1:
        outA = {k: b1.get_tensor(k) for k in b1.keys()}
    with safe_open(str(out / "model-00002-of-00002.safetensors"), framework="pt") as b2:
        outB = {k: b2.get_tensor(k) for k in b2.keys()}
    for layer, a in alphas.items():
        S_, O_ = (srcA, outA) if layer < 2 else (srcB, outB)
        p = f"model.layers.{layer}."
        for name in ("self_attn.q_a_proj.weight", "self_attn.kv_a_proj_with_mqa.weight") + (
                ("self_attn.indexer.wk.weight",) if layer == 0 else ()):
            _m, exp, _st = SPR.select(S_[p + name], S_[p + name + "_scale_inv"], nd[layer], a)
            ok_t &= torch.equal(O_[p + name].view(torch.uint8), exp.view(torch.uint8))
            ok_t &= torch.equal(O_[p + name + "_scale_inv"], S_[p + name + "_scale_inv"])
        if layer == 0:
            k = p + "self_attn.indexer.weights_proj.weight"
            ok_t &= torch.equal(O_[k], SPR.bake_bf16(S_[k], nd[0], 1.5))
    untouched = all(torch.equal(outA[k].reshape(-1).view(torch.uint8), srcA[k].reshape(-1).view(torch.uint8))
                    for k in srcA if k.startswith("model.layers.1.") or "o_proj" in k or "mlp." in k or "layernorm" in k)
    rep = json.loads((out / "bake_report.json").read_text())
    keys = sorted(t["key"] for t in rep["tensors"])
    exp_keys = sorted([f"model.layers.0.self_attn.{n}.weight" for n in ("q_a_proj", "kv_a_proj_with_mqa", "indexer.wk",
                                                                         "indexer.weights_proj")]
                      + [f"model.layers.2.self_attn.{n}.weight" for n in ("q_a_proj", "kv_a_proj_with_mqa")])
    m1_ok = all(t["method"] in SPR.TIE_ORDER and t["candidates"][t["method"]]["qualifies"]
                for t in rep["tensors"] if t["kind"] == "fp8")
    links_ok = all((out / n).is_symlink() for n in ("config.json", "tokenizer.json")) and not any(
        (out / n).is_symlink() for n in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"))
    sums_ok = all(sha(out / ln.split("  ")[1]) == ln.split("  ")[0]
                  for ln in (out / "SHA256SUMS").read_text().splitlines() if ln)
    meta = json.loads((out / "bake_meta.json").read_text())
    check("B1 happy path: exact targets, untouched rest, symlinks, index, SUMS, report, meta",
          rc == 0 and ok_t and untouched and keys == exp_keys and m1_ok and links_ok and sums_ok
          and (out / "model.safetensors.index.json").read_bytes() == (src / "model.safetensors.index.json").read_bytes()
          and meta["control_sha256"] == sha(cp) and meta["alphas"] == {"0": 1.5, "2": -0.7},
          (rc, o, ok_t, untouched, keys, m1_ok, links_ok, sums_ok))
    check("B5 loader normalisation d/(||d|| + 1e-8) (bf16 path)",
          torch.equal(outA["model.layers.0.self_attn.indexer.weights_proj.weight"],
                      SPR.bake_bf16(srcA["model.layers.0.self_attn.indexer.weights_proj.weight"],
                                    dirs[0].float() / (dirs[0].float().norm() + 1e-8), 1.5)))

    full = {"model-00001-of-00002.safetensors": [(0, k, "x") for k in exp_keys if ".0." in k],
            "model-00002-of-00002.safetensors": [(2, k, "x") for k in exp_keys if ".2." in k]}
    bad = TOOL.verify(src, out, full)
    os.replace(out / "model-00002-of-00002.safetensors", W / "kept.safetensors")
    os.symlink(src / "model-00002-of-00002.safetensors", out / "model-00002-of-00002.safetensors")
    bad2 = TOOL.verify(src, out, full)
    tam = dict(outA)
    tam["model.layers.1.input_layernorm.weight"] = torch.zeros(H, dtype=torch.bfloat16)
    os.unlink(out / "model-00001-of-00002.safetensors")
    save_file(tam, str(out / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
    bad3 = TOOL.verify(src, out, full)
    check("B7 verify flags a symlinked target shard and a changed untouched tensor",
          bad == [] and any("not a regular file" in b for b in bad2) and any("untouched tensor" in b for b in bad3),
          (bad, bad2, bad3))

    src2 = W / "src2"
    make_ckpt(src2, extra_reader=True)
    rc, o = run(src2, W / "out2", cp, dp)
    check("B2 unlisted reader -> rc 2, no --out", rc == 2 and "unlisted reader" in o and not (W / "out2").exists(), o)

    rc1, o1 = run(src, W / "out3", cp, dp, csha="0" * 64)
    rc2, o2 = run(src, W / "out4", cp, dp, dsha="0" * 64)
    check("B3 pin mismatch -> rc 2", rc1 == 2 and rc2 == 2 and not (W / "out3").exists(), (o1, o2))

    (W / "out5").mkdir()
    rc, o = run(src, W / "out5", cp, dp)
    check("B4 existing --out -> rc 2", rc == 2 and "exists" in o, o)

    (W / "x").mkdir()
    cpx, dpx, _ = make_inputs(W / "x", pa={"enabled": True, "direction_path": "x", "alpha_per_layer": {"0": 1.0},
                                          "layers": [0]})
    rc1, o1 = run(src, W / "out6", cpx, dpx)
    (W / "y").mkdir()
    cpy, dpy, _ = make_inputs(W / "y", pa={"enabled": True, "direction_path": "x", "alpha": 0.5,
                                          "alpha_per_layer": {"0": 1.0}})
    rc2, o2 = run(src, W / "out7", cpy, dpy)
    check("B6 unknown section key / ambiguous global alpha -> rc 2", rc1 == 2 and rc2 == 2, (o1, o2))

    # BUG-325: controls whose runtime effect is not pre_attn alone -> rc 2, --out not created
    pa_ok = {"enabled": True, "direction_path": "/x/dir.pt", "alpha_per_layer": {"0": 1.5, "1": 0.0, "2": -0.7}}

    def ctl_case(tag, extra):
        d = W / f"c-{tag}"
        d.mkdir()
        cpc, dpc, _ = make_inputs(d)
        cpc.write_text(json.dumps({"pre_attn_intervention": pa_ok, **extra}))
        out = W / f"out-{tag}"
        rc, o = run(src, out, cpc, dpc)
        return rc, o, out.exists()

    sec_res = {s: ctl_case(s, {s: {"enabled": True}}) for s in TOOL.OTHER_SECTIONS}
    check("B11 each enabled non-pre_attn section -> rc 2, no --out",
          all(rc == 2 and "does not reproduce" in o and s in o and not ex for s, (rc, o, ex) in sec_res.items()),
          {s: (rc, o.strip()[-120:], ex) for s, (rc, o, ex) in sec_res.items()})
    off_res = ctl_case("other-off", {s: {"enabled": False} for s in TOOL.OTHER_SECTIONS})
    check("B11b every other section present but disabled -> accepted (rc 0)", off_res[0] == 0, off_res[:2])

    go_def = ctl_case("gate-default", {"gate_offset": {"directions": [{"path": "/x/g.pt"}]}})
    lf_def = ctl_case("lf-default", {"logit_floor": {"floor_values_path": None}})
    nondict = ctl_case("nondict", {"residual_direction": True})
    check("B11c gate_offset without an enabled key (runtime default on) -> rc 2; logit_floor without one (default "
          "off) accepted; a non-object section -> rc 2",
          go_def[0] == 2 and "gate_offset" in go_def[1] and not go_def[2] and lf_def[0] == 0
          and nondict[0] == 2 and "not JSON objects" in nondict[1], (go_def[:2], lf_def[:2], nondict[:2]))

    prof = ctl_case("profiles", {"profiles": {"a": {"pre_attn_intervention": pa_ok}}})
    leg = {k: ctl_case(k, {k: {"enabled": True}}) for k in TOOL.LEGACY_SECTION_KEYS}
    check("B12 profiles-form control and each legacy strategy_* key -> rc 2, no --out",
          prof[0] == 2 and "profiles" in prof[1] and not prof[2]
          and all(rc == 2 and k in o and not ex for k, (rc, o, ex) in leg.items()),
          (prof, {k: v[:2] for k, v in leg.items()}))

    top_off = ctl_case("top-off", {"enabled": False})
    top_on = ctl_case("top-on", {"enabled": True})
    check("B13 top-level enabled false -> rc 2; true -> accepted",
          top_off[0] == 2 and "top-level enabled" in top_off[1] and not top_off[2] and top_on[0] == 0,
          (top_off[:2], top_on[:2]))

    lay_out = ctl_case("layers-out", {"layers": [0, 1]})      # layer 2 has alpha -0.7 but is not a target layer
    lay_in = ctl_case("layers-in", {"layers": [0, 2]})        # layer 1 (alpha 0) outside: fine
    lay_bad = ctl_case("layers-bad", {"layers": "0,2"})
    check("B14 non-zero alpha outside top-level layers -> rc 2; covering list accepted; non-list refused",
          lay_out[0] == 2 and "outside the top-level layers" in lay_out[1] and "[2]" in lay_out[1]
          and not lay_out[2] and lay_in[0] == 0 and lay_bad[0] == 2,
          (lay_out[:2], lay_in[:2], lay_bad[:2]))

    rc, o = run(src, W / "out8", cp, dp, extra=("--report-only",))
    names = sorted(p.name for p in (W / "out8").iterdir())
    check("B8 --report-only: report + meta + SUMS, no shards", rc == 0 and names == ["SHA256SUMS", "bake_meta.json",
                                                                                      "bake_report.json"], (rc, names, o))

    fp8_recs = [x for x in rep["tensors"] if x["kind"] == "fp8"]
    fields = {"M1", "M2", "M2_abs", "M3", "M3g_mean", "M3g_max", "changed_codes", "changed_per_row_mean",
              "changed_per_row_max", "qualifies"}
    rec_ok = all(set(x["candidates"]) == set(SPR.TIE_ORDER) and all(set(c) == fields for c in x["candidates"].values())
                 and set(x["coherence"]) == {"median", "p99", "max"} and "alpha" in x for x in fp8_recs)
    summ = rep["summary"]
    rule_ok = summ["rule"] == {"M1_min": 0.99, "M2_max": 0.02, "M2_abs_max": 0.005, "tie_order": ["SPR", "B4", "RTN"],
                               "b4_rounds": 4, "m3g_flag": 5.0}
    check("B10 record fields, summary counts and rule constants",
          rec_ok and rule_ok and sum(summ["method_counts"].values()) == len(fp8_recs) == 5 and summ["refused"] == [],
          (rec_ok, rule_ok, summ["method_counts"], len(fp8_recs)))

    real_q = TOOL.SPR.qualifies
    TOOL.SPR.qualifies = lambda st: False          # force every FP8 candidate to fail the selection rule
    try:
        rc, o = run(src, W / "out9", cp, dp)
    finally:
        TOOL.SPR.qualifies = real_q
    names9 = sorted(p.name for p in (W / "out9").iterdir())
    rep9 = json.loads((W / "out9" / "bake_report.json").read_text())
    meta9 = json.loads((W / "out9" / "bake_meta.json").read_text())
    check("B9 no qualifying method -> rc 3, report + meta only, no shard / symlink, refusals listed",
          rc == 3 and "BAKE REFUSED" in o and names9 == ["SHA256SUMS", "bake_meta.json", "bake_report.json"]
          and meta9["shards_written"] is False and len(rep9["summary"]["refused"]) == 5
          and all(set(r["candidates"]) == set(SPR.TIE_ORDER) for r in rep9["summary"]["refused"]),
          (rc, o, names9, meta9.get("shards_written"), len(rep9["summary"]["refused"])))

print(f"\n{'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)

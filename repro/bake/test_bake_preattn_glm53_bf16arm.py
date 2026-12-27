#!/usr/bin/env python3
"""CPU tests for the BF16 comparison arm (bf16arm_core.py + bake_preattn_glm53_bf16arm.py); synthetic weights only.
  A1 quant_rtn_block: scale_inv = amax/448 per [128,128] block incl. partial blocks; codes = clamp(W/s) cast; error
     within e4m3 half-step; each block's amax element -> +-448; an all-zero block -> scale 0, codes 0; no NaN
  A2 drift: identical -> frac 1, rel 0, log2 0; reference = quant(2W) -> codes identical, |log2| = 1, rel_err 0.5
  A3 ref_stats: Wq = exact edit -> M1 1, M2 0, M3 0; Wq = R -> M1 0, M2 1
  A4 edit_fp32 = W - a (W d) d^T and W' d = (1 - a) W d for a unit d
  E1 --mode unedited with a vendor built by our recipe: rc 0; every output tensor bit-identical to the vendor's; index
     byte-identical; other files symlinks; pooled drift frac 1 / rel 0; no non-converted mismatch; SUMS verifies;
     the fixture has scale_inv keys in another shard than their weight (routing by the vendor index)
  E2 --mode edited: targets = quant(edit_fp32(bf16)) (FP8) / spr_core.bake_bf16 (bf16 reader); alpha-0 layer and
     non-reader FP8 tensors equal the vendor's; record counts and fields; M1 vs exact > 0.9
  E3 a vendor tensor that differs from our recipe and a non-converted vendor tensor that differs from the BF16
     source are reported (frac < 1, rel_err > 0; listed in other_not_equal_vendor), rc 0
  E4 --report-only: report + meta + SUMS only
  E5 refusals (rc 2, and no --out where the refusal precedes the shard pass): index pin; key-set mismatch; --out
     exists; edited without control; unedited with control; config mismatch; vendor FP8 key not e4m3; BUG-325
     control scope (inherited from the SPR tool)
  E5b write mode: a mid-pass refusal (a vendor FP8 key stored as bf16) says the --out is
      PARTIAL (quarantine, fresh --out); that dir has no SHA256SUMS / index; pre-pass refusals do not say PARTIAL
  E6 verify() flags a shard with a changed dtype and a regular file where a symlink belongs
  E7 CUDA equivalence of quant_rtn_block / drift (bitwise) -- runs only where CUDA is available, else SKIP (not PASS)
Run: python3 -I -B test_bake_preattn_glm53_bf16arm.py   (exit 0 = all pass; needs torch + safetensors)
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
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
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


ARM = _load("bf16arm_core", "bf16arm_core.py")
TOOL = _load("bf16arm_tool", "bake_preattn_glm53_bf16arm.py")
SPR = TOOL.SPRT.SPR
fails = []
H = 256
g = torch.Generator().manual_seed(11)


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name}" + ("" if cond else f"  [{str(detail)[:400]}]"))
    if not cond:
        fails.append(name)


def bits(t):
    return t.view(torch.uint8) if t.dtype == ARM.FP8 else t


def teq(a, b):
    return a.dtype == b.dtype and list(a.shape) == list(b.shape) and torch.equal(bits(a), bits(b))


# ---------------- A: core ----------------
w = torch.randn(300, 260, generator=g) * 0.05
w[128:256, 128:256] = 0.0                                   # one all-zero block
codes, s = ARM.quant_rtn_block(w)
man_s = torch.zeros(3, 3)
for i in range(3):
    for j in range(3):
        man_s[i, j] = w[i * 128:(i + 1) * 128, j * 128:(j + 1) * 128].abs().max() / 448.0
sm = s.repeat_interleave(128, 0).repeat_interleave(128, 1)[:300, :260]
man_codes = torch.where(sm > 0, w / sm.clamp_min(1e-30), torch.zeros_like(w)).clamp(-448, 448).to(ARM.FP8)
dq = ARM.dequant(codes, s)
err_ok = bool(((dq - w).abs() <= torch.maximum(w.abs() * 2 ** -4, sm * 2 ** -10) + 1e-12).all())
amax_ok = True
for i in range(3):
    for j in range(3):
        blk_w = w[i * 128:(i + 1) * 128, j * 128:(j + 1) * 128]
        blk_c = codes[i * 128:(i + 1) * 128, j * 128:(j + 1) * 128].float()
        if float(blk_w.abs().max()) > 0:
            idx = blk_w.abs().argmax()
            amax_ok &= abs(float(blk_c.flatten()[idx])) == 448.0
zero_ok = float(s[1, 1]) == 0.0 and bool((codes[128:256, 128:256].float() == 0).all())
check("A1 quant_rtn_block: scales, codes, error bound, amax -> 448, zero block, no NaN",
      s.dtype == torch.float32 and list(s.shape) == [3, 3] and torch.equal(s, man_s)
      and torch.equal(codes.view(torch.uint8), man_codes.view(torch.uint8)) and err_ok and amax_ok and zero_ok
      and ARM.nan_codes(codes) == 0, (torch.equal(s, man_s), err_ok, amax_ok, zero_ok))

d0 = ARM.drift(codes, s, codes, s)
c2, s2 = ARM.quant_rtn_block(w * 2)
d2 = ARM.drift(codes, s, c2, s2)
check("A2 drift identical / reference quant(2W)",
      d0["codes_identical_frac"] == 1.0 and d0["rel_err"] == 0.0 and d0["scale_log2_abs_max"] == 0.0
      and d2["codes_identical_frac"] == 1.0 and abs(d2["scale_log2_abs_mean"] - 1.0) < 1e-6
      and abs(d2["scale_log2_abs_max"] - 1.0) < 1e-6 and abs(d2["rel_err"] - 0.5) < 1e-6
      and d2["scale_zero_mismatch"] == 0, (d0, d2))

R = torch.randn(64, H, generator=g)
dd = torch.randn(H, generator=g)
dd = dd / dd.norm()
st1 = ARM.ref_stats(ARM.edit_fp32(R, dd, 1.3), R, dd, 1.3)
st0 = ARM.ref_stats(R, R, dd, 1.3)
check("A3 ref_stats exact edit / no edit",
      abs(st1["M1"] - 1) < 1e-5 and st1["M2"] < 1e-5 and st1["M3"] < 1e-5 and abs(st0["M1"]) < 1e-9
      and abs(st0["M2"] - 1) < 1e-6, (st1, st0))

we = ARM.edit_fp32(R, dd, 0.7)
check("A4 edit_fp32 formula and along-d scaling",
      torch.allclose(we, R - 0.7 * torch.outer(R @ dd, dd), atol=1e-6)
      and torch.allclose(we @ dd, 0.3 * (R @ dd), atol=1e-4), float((we @ dd - 0.3 * (R @ dd)).abs().max()))


# ---------------- E: tool on a synthetic checkpoint pair ----------------
def layer_keys(i):
    ks = {f"model.layers.{i}.input_layernorm.weight": ("bf16", [H]),
          f"model.layers.{i}.self_attn.q_a_proj.weight": ("fp8", [160, H]),
          f"model.layers.{i}.self_attn.kv_a_proj_with_mqa.weight": ("fp8", [96, H]),
          f"model.layers.{i}.self_attn.indexer.weights_proj.weight": ("bf16", [32, H]),
          f"model.layers.{i}.self_attn.o_proj.weight": ("fp8", [H, 192]),
          f"model.layers.{i}.mlp.experts.0.down_proj.weight": ("fp8", [H, 130]),
          f"model.layers.{i}.mlp.gate.e_score_correction_bias": ("f32", [8])}
    if i != 1:
        ks[f"model.layers.{i}.self_attn.indexer.wk.weight"] = ("fp8", [128, H])
    return ks


SPEC = {"model.embed_tokens.weight": ("bf16", [50, H]), "lm_head.weight": ("bf16", [50, H]),
        "model.norm.weight": ("bf16", [H])}
for i in range(3):
    SPEC.update(layer_keys(i))
BASE = {}
for k, (kind, shp) in SPEC.items():
    t = torch.randn(*shp, generator=g) * 0.05
    BASE[k] = t.float() if kind == "f32" else t.to(torch.bfloat16)
CFG = {"architectures": ["GlmMoeDsaForCausalLM"], "hidden_size": H, "num_hidden_layers": 3,
       "num_nextn_predict_layers": 0, "vocab_size": 50}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_bf16(root: Path, base=BASE, drop=None):
    root.mkdir(parents=True)
    keys = sorted(k for k in base if k != drop)
    halves = (keys[: len(keys) // 2], keys[len(keys) // 2:])
    wm = {}
    for n, ks in enumerate(halves):
        name = f"model-{n + 1:05d}-of-00002.safetensors"
        save_file({k: base[k].contiguous() for k in ks}, str(root / name), metadata={"format": "pt"})
        wm.update({k: name for k in ks})
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}, sort_keys=True))
    (root / "config.json").write_text(json.dumps(CFG))


def write_fp8(root: Path, vendor_overrides=None, cfg_over=None, bf16_as_fp8_key=None):
    """Vendor FP8 built by OUR recipe from BASE (so E1 must reproduce it bit for bit), split into 3 shards."""
    root.mkdir(parents=True)
    tens = {}
    for k, (kind, _shp) in SPEC.items():
        if kind == "fp8":
            c, s = ARM.quant_rtn_block(BASE[k].float())
            tens[k], tens[k + "_scale_inv"] = c, s
        else:
            tens[k] = BASE[k]
    for k, v in (vendor_overrides or {}).items():
        tens[k] = v
    if bf16_as_fp8_key:
        tens[bf16_as_fp8_key] = BASE[bf16_as_fp8_key]
    keys = sorted(tens)
    wm = {}
    for n in range(3):
        ks = keys[n::3]
        name = f"model-{n + 1:05d}-of-00003.safetensors"
        save_file({k: tens[k].contiguous() for k in ks}, str(root / name), metadata={"format": "pt"})
        wm.update({k: name for k in ks})
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}, sort_keys=True))
    cfg = dict(CFG, quantization_config={"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]})
    cfg.update(cfg_over or {})
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "tokenizer.json").write_text("{}")
    (root / "generation_config.json").write_text("{}")
    return tens


def run(b, f, out, mode, ctl=None, dp=None, bsha=None, fsha=None, extra=()):
    a = ["--bf16-src", str(b), "--bf16-index-sha256", bsha or sha(b / "model.safetensors.index.json"),
         "--fp8-ref", str(f), "--fp8-index-sha256", fsha or sha(f / "model.safetensors.index.json"),
         "--out", str(out), "--mode", mode]
    if ctl is not None:
        a += ["--control", str(ctl), "--control-sha256", sha(ctl)]
    if dp is not None:
        a += ["--direction", str(dp), "--direction-sha256", sha(dp)]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = TOOL.main(a + list(extra))
    return rc, buf.getvalue()


def load_all(d: Path):
    wm = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
    outd = {}
    for shard in sorted(set(wm.values())):
        with safe_open(str(d / shard), framework="pt") as f:
            for k in f.keys():
                outd[k] = f.get_tensor(k)
    return outd


def sums_ok(d: Path):
    for line in (d / "SHA256SUMS").read_text().splitlines():
        h, n = line.split("  ", 1)
        if sha(d / n) != h:
            return False
    return True


with tempfile.TemporaryDirectory(prefix="bf16arm-test-") as td:
    W = Path(td)
    B, F = W / "bf16", W / "fp8"
    write_bf16(B)
    VT = write_fp8(F)
    dirs = torch.randn(3, H, generator=g) * 3.0
    dp = W / "dir.pt"
    torch.save(dirs, dp)
    ctl = W / "control.json"
    ctl.write_text(json.dumps({"pre_attn_intervention": {"enabled": True, "direction_path": "/x/dir.pt",
                                                         "alpha_per_layer": {"0": 1.5, "1": 0.0, "2": -0.7}}}))

    wmf0 = json.loads((F / "model.safetensors.index.json").read_text())["weight_map"]
    cross = sum(1 for k in wmf0 if k.endswith("_scale_inv") and wmf0[k] != wmf0[k[: -len("_scale_inv")]])
    rc, o = run(B, F, W / "o1", "unedited")
    got = load_all(W / "o1") if rc == 0 else {}
    rep = json.loads((W / "o1" / "bake_report.json").read_text()) if rc == 0 else {"summary": {}}
    dv = rep["summary"].get("drift_vs_vendor", {}).get("all", {})
    others = sorted(p.name for p in (W / "o1").iterdir() if p.is_symlink()) if rc == 0 else []
    check("E1 unedited reproduces a recipe-built vendor bit for bit",
          rc == 0 and set(got) == set(VT) and all(teq(got[k], VT[k]) for k in VT)
          and (W / "o1" / "model.safetensors.index.json").read_bytes()
          == (F / "model.safetensors.index.json").read_bytes()
          and others == ["config.json", "generation_config.json", "tokenizer.json"]
          and dv.get("codes_identical_frac") == 1.0 and dv.get("rel_err_pooled") == 0.0
          and rep["summary"]["other_not_equal_vendor"] == [] and sums_ok(W / "o1")
          and rep["summary"]["fp8_tensors"] == 14 and cross > 0, (rc, o[-300:], dv, others, cross))

    rc, o = run(B, F, W / "o2", "edited", ctl, dp)
    got = load_all(W / "o2") if rc == 0 else {}
    rep = json.loads((W / "o2" / "bake_report.json").read_text()) if rc == 0 else {"summary": {}, "fp8_tensors": []}
    meta = json.loads((W / "o2" / "bake_meta.json").read_text()) if rc == 0 else {}
    nd = {i: dirs[i].float() / (dirs[i].float().norm() + 1e-8) for i in range(3)}
    alpha = {0: 1.5, 1: 0.0, 2: -0.7}
    ok, bad = True, []
    for k, (kind, _s) in SPEC.items():
        layer = int(k.split(".")[2]) if k.startswith("model.layers.") else None
        reader = layer is not None and alpha[layer] != 0.0 and any(
            k.endswith(x) for x in TOOL.SPRT.TARGET_SUFFIXES)
        if reader and kind == "fp8":
            c, s_ = ARM.quant_rtn_block(ARM.edit_fp32(BASE[k].float(), nd[layer], alpha[layer]))
            this = teq(got.get(k, torch.zeros(0)), c) and teq(got.get(k + "_scale_inv", torch.zeros(0)), s_)
        elif reader:
            this = teq(got.get(k, torch.zeros(0)), SPR.bake_bf16(BASE[k], nd[layer], alpha[layer]))
        else:
            this = teq(got.get(k, torch.zeros(0)), VT[k]) and (kind != "fp8" or teq(got[k + "_scale_inv"],
                                                                                     VT[k + "_scale_inv"]))
        if not this:
            ok = False
            bad.append(k)
    ed = [r for r in rep["fp8_tensors"] if r.get("edited")]
    fields_ok = all({"baseline_drift_vs_vendor", "m1_vs_own_unedited", "m1_vs_vendor", "m1_vs_exact_bf16",
                     "drift_vs_vendor", "quant_err_ours", "quant_err_vendor", "layer", "alpha"} <= set(r) for r in ed)
    m1_ok = all(r["m1_vs_exact_bf16"]["M1"] > 0.9 for r in ed)
    check("E2 edited: targets edited exactly then requantized; rest equals vendor; records",
          rc == 0 and ok and set(got) == set(VT) and rep["summary"]["edited_fp8"] == 6
          and rep["summary"]["edited_other"] == 2 and len(ed) == 6 and fields_ok and m1_ok
          and meta.get("alphas") == {"0": 1.5, "2": -0.7} and sums_ok(W / "o2"),
          (rc, o[-300:], bad, rep["summary"].get("edited_fp8"), fields_ok, m1_ok))

    F3 = W / "fp8-drift"
    kq = "model.layers.1.mlp.experts.0.down_proj.weight"
    c3, s3 = ARM.quant_rtn_block(BASE[kq].float() + 0.01 * torch.randn(H, 130, generator=g))
    kn = "model.norm.weight"
    write_fp8(F3, vendor_overrides={kq: c3, kq + "_scale_inv": s3, kn: (BASE[kn].float() + 1).to(torch.bfloat16)})
    rc, o = run(B, F3, W / "o3", "unedited")
    rep = json.loads((W / "o3" / "bake_report.json").read_text()) if rc == 0 else {"fp8_tensors": [], "summary": {}}
    r3 = [r for r in rep["fp8_tensors"] if r["key"] == kq]
    rest = [r for r in rep["fp8_tensors"] if r["key"] != kq]
    check("E3 vendor drift and non-converted mismatch reported, rc 0",
          rc == 0 and len(r3) == 1 and r3[0]["drift_vs_vendor"]["codes_identical_frac"] < 1.0
          and r3[0]["drift_vs_vendor"]["rel_err"] > 0 and all(r["drift_vs_vendor"]["rel_err"] == 0 for r in rest)
          and rep["summary"]["other_not_equal_vendor"] == [kn], (rc, o[-300:], r3[:1]))

    rc, o = run(B, F, W / "o4", "edited", ctl, dp, extra=("--report-only",))
    names = sorted(p.name for p in (W / "o4").iterdir()) if (W / "o4").exists() else []
    check("E4 --report-only writes report + meta + SUMS only",
          rc == 0 and names == ["SHA256SUMS", "bake_meta.json", "bake_report.json"], (rc, names, o[-200:]))

    ref = {}
    ref["pin"] = run(B, F, W / "r1", "unedited", bsha="0" * 64)
    Bm = W / "bf16-missing"
    write_bf16(Bm, drop="model.layers.2.mlp.gate.e_score_correction_bias")
    ref["keyset"] = run(Bm, F, W / "r2", "unedited")
    (W / "r3").mkdir()
    ref["exists"] = run(B, F, W / "r3", "unedited")
    ref["no-control"] = run(B, F, W / "r4", "edited")
    ref["unedited+control"] = run(B, F, W / "r5", "unedited", ctl, dp)
    Fc = W / "fp8-cfg"
    write_fp8(Fc, cfg_over={"hidden_size": 512})
    ref["config"] = run(B, Fc, W / "r6", "unedited")
    Fd = W / "fp8-dtype"
    write_fp8(Fd, bf16_as_fp8_key="model.layers.0.mlp.experts.0.down_proj.weight")
    ref["vendor-dtype"] = run(B, Fd, W / "r7", "unedited")
    ctl325 = W / "control325.json"
    ctl325.write_text(json.dumps({"pre_attn_intervention": json.loads(ctl.read_text())["pre_attn_intervention"],
                                  "gate_offset": {"enabled": True}}))
    ref["bug325"] = run(B, F, W / "r8", "edited", ctl325, dp)
    Fp = W / "fp8-partial"
    write_fp8(Fp, bf16_as_fp8_key="model.layers.2.mlp.experts.0.down_proj.weight")
    rcp, op = run(B, Fp, W / "r9", "unedited")
    names9 = sorted(p.name for p in (W / "r9").iterdir()) if (W / "r9").exists() else None
    pre = ("pin", "keyset", "exists", "no-control", "unedited+control", "config", "bug325")
    check("E5b mid-pass refusal in write mode names --out as PARTIAL; no SHA256SUMS / index in it; pre-pass "
          "refusals do not say PARTIAL",
          rcp == 2 and f"--out {W / 'r9'} is PARTIAL" in op and "fresh --out" in op and names9 is not None
          and "SHA256SUMS" not in names9 and "model.safetensors.index.json" not in names9
          and all("PARTIAL" not in ref[k][1] for k in pre), (rcp, op[-300:], names9))
    check("E5 refusals -> rc 2 (no --out where the refusal precedes the shard pass)",
          all(rc == 2 and "BAKE REFUSED" in o for rc, o in ref.values())
          and not any((W / n).exists() for n in ("r1", "r2", "r4", "r5", "r6", "r8"))
          and "e4m3fn" in ref["vendor-dtype"][1] and "gate_offset" in ref["bug325"][1],
          {k: (rc, o.strip()[-100:]) for k, (rc, o) in ref.items()})

    o1 = W / "o1"
    lay = {}
    wmf = json.loads((F / "model.safetensors.index.json").read_text())["weight_map"]
    for shard in sorted(set(wmf.values())):
        with safe_open(str(F / shard), framework="pt") as f:
            lay[shard] = {k: (f.get_slice(k).get_dtype(), list(f.get_slice(k).get_shape())) for k in f.keys()}
    clean = TOOL.verify(F, o1, lay)
    vic = sorted(lay)[0]
    os.chmod(o1 / vic, 0o644)
    t = {}
    with safe_open(str(o1 / vic), framework="pt") as f:
        for k in f.keys():
            t[k] = f.get_tensor(k)
    k0 = sorted(k for k in t if t[k].dtype == torch.bfloat16)[0]
    t[k0] = t[k0].float()
    save_file(t, str(o1 / vic), metadata={"format": "pt"})
    os.unlink(o1 / "tokenizer.json")
    (o1 / "tokenizer.json").write_text("{}")
    bad = TOOL.verify(F, o1, lay)
    check("E6 verify flags a changed dtype and a non-symlink",
          clean == [] and any(k0 in b for b in bad) and any("tokenizer.json" in b for b in bad), (clean, bad))

    if torch.cuda.is_available():
        x = torch.randn(1000, 700, generator=g) * 0.02
        cc, sc = ARM.quant_rtn_block(x)
        cg, sg = ARM.quant_rtn_block(x.cuda())
        dc = ARM.drift(cc, sc, *ARM.quant_rtn_block(x * 1.5))
        dg = ARM.drift(cg, sg, *ARM.quant_rtn_block((x * 1.5).cuda()))
        check("E7 CUDA quant / drift bitwise equal to CPU",
              torch.equal(cc.view(torch.uint8), cg.cpu().view(torch.uint8)) and torch.equal(sc, sg.cpu())
              and dc["codes_identical"] == dg["codes_identical"], (dc, dg))
    else:
        print("SKIP E7 CUDA equivalence (no CUDA here; runs on the GPU host)")

print(f"\n{'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)

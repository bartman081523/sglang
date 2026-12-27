#!/usr/bin/env python3
"""GLM-5.3 pre_attn bake, BF16 comparison arm (repro/docs/bake.md, BF16 route).

Builds a full FP8 checkpoint in the vendor's layout from the BF16 source:
  1. every h_n reader at a layer with alpha != 0 is edited exactly in fp32, W' = W (I - alpha d d^T) (no bf16
     rounding in between); --mode unedited skips the edit (the arm's unedited-requant control checkpoint);
  2. EVERY tensor that is FP8 in the vendor checkpoint (exactly the keys with a `*_scale_inv` in the vendor index) is
     requantized by our recipe (bf16arm_core.quant_rtn_block: [128, 128] blocks, scale_inv = amax / 448, RTN);
  3. every other tensor is copied from the BF16 source unchanged (the edited bf16 reader indexer.weights_proj gets
     the exact edit, as in the SPR tool); whether each equals the vendor FP8 checkpoint's copy is reported, not fixed.
Control, direction and target-layer handling are the SPR tool's (bake_preattn_glm53_spr.load_alphas / load_directions
/ plan_targets, incl. the BUG-325 control-scope refusals), so both arms bake the same (layer, alpha, d) set.

Readouts (bake_report.json), per FP8 tensor:
  - B-D vs the vendor FP8: identical-code fraction, |log2| of our block scales over the vendor's (mean / max),
    zero-scale mismatches, ||dequant(ours) - dequant(vendor)|| / ||dequant(vendor)||;
  - for an edited tensor additionally the arm's baseline drift (our requant of the UNEDITED BF16 vs the vendor) and
    B-M1 (M1/M2/M2_abs/M3) against three references: our unedited requant (what the edit added), the vendor FP8 (what
    a user gets relative to the vendor model) and the exact fp32 BF16 weight;
  - the quantization error of ours and of the vendor's against the fp32 BF16 weight;
  pooled summaries for edited / unedited tensors; per non-converted tensor the vendor-equality record.

Usage (on the weights host):
  bake_preattn_glm53_bf16arm.py --bf16-src <dir> --bf16-index-sha256 <hex> --fp8-ref <vendor FP8 dir>
      --fp8-index-sha256 <hex> --out <NEW dir> --mode edited|unedited
      [--control <json> --control-sha256 <hex> --direction <pt> --direction-sha256 <hex>]  (required for edited)
      [--report-only] [--device cpu|cuda[:N]]
Writes, in a NEW --out dir: one regular shard per vendor FP8 shard name (same key set, dtypes and shapes as the
vendor's), model.safetensors.index.json copied from --fp8-ref (byte-identical), every other --fp8-ref file as a
symlink (config.json carries the vendor quantization_config), bake_report.json, bake_meta.json, SHA256SUMS.
--report-only computes every readout and writes no shard / symlink / index.
Exit: 0 done; 2 refused (bad args / pins / precondition); 4 post-write verification failed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m  # dataclasses resolve string annotations via sys.modules
    spec.loader.exec_module(m)
    return m


SPRT = _load("bake_preattn_glm53_spr", "bake_preattn_glm53_spr.py")
ARM = _load("bf16arm_core", "bf16arm_core.py")
Refused = SPRT.Refused
sha256_file = SPRT.sha256_file
INDEX = "model.safetensors.index.json"
CFG_MUST_MATCH = ("architectures", "hidden_size", "num_hidden_layers", "num_nextn_predict_layers", "vocab_size")
CFG_IGNORE = {"quantization_config", "torch_dtype", "dtype"}
PARTIAL_OUT: list[str] = []      # set while a write-mode shard pass is in progress (a refusal leaves a partial --out)
REC_DROP = ("diff2", "ref2", "err2", "true2", "scale_log2_abs_sum", "scale_log2_n")


def _st_dtype(t) -> str:
    return str(t.dtype).replace("torch.", "")


def check_sources(bf16: Path, fp8: Path, bf16_sha: str, fp8_sha: str) -> tuple[dict, dict, dict, list]:
    for p, want, what in ((bf16 / INDEX, bf16_sha, "bf16 index"), (fp8 / INDEX, fp8_sha, "fp8 index")):
        got = sha256_file(p)
        if got != want:
            raise Refused(f"{what} sha {got} != pinned {want}")
    cb = json.loads((bf16 / "config.json").read_text())
    cf = json.loads((fp8 / "config.json").read_text())
    if cb.get("quantization_config"):
        raise Refused("the BF16 source has a quantization_config")
    q = cf.get("quantization_config") or {}
    if (q.get("quant_method"), q.get("fmt"), q.get("weight_block_size")) != ("fp8", "e4m3", [128, 128]):
        raise Refused(f"unexpected vendor quantization_config {q}")
    bad = [k for k in CFG_MUST_MATCH if cb.get(k) != cf.get(k)]
    if bad:
        raise Refused(f"BF16 and FP8 configs differ on {bad}")
    cfg_diff = sorted(k for k in set(cb) | set(cf) if k not in CFG_IGNORE and cb.get(k) != cf.get(k))
    wb = json.loads((bf16 / INDEX).read_text())["weight_map"]
    wf = json.loads((fp8 / INDEX).read_text())["weight_map"]
    scales = {k for k in wf if k.endswith("_scale_inv")}
    orphan = sorted(k for k in scales if k[: -len("_scale_inv")] not in wf)
    if orphan:
        raise Refused(f"vendor scale_inv keys without a weight: {orphan[:5]} ({len(orphan)})")
    want = set(wf) - scales
    if set(wb) != want:
        miss, extra = sorted(want - set(wb)), sorted(set(wb) - want)
        raise Refused(f"BF16 key set != vendor key set minus scale_inv: missing {len(miss)} {miss[:3]}, "
                      f"extra {len(extra)} {extra[:3]}")
    return cb, wb, wf, cfg_diff


def _pool(recs: list[dict], field: str) -> dict:
    xs = [r[field] for r in recs if field in r]
    if not xs:
        return {"tensors": 0}
    numel = sum(x["numel"] for x in xs)
    d2, r2 = sum(x["diff2"] for x in xs), sum(x["ref2"] for x in xs)
    n_lr = sum(x["scale_log2_n"] for x in xs)
    return {"tensors": len(xs), "numel": numel,
            "codes_identical_frac": sum(x["codes_identical"] for x in xs) / numel if numel else 1.0,
            "rel_err_pooled": (d2 ** 0.5) / (r2 ** 0.5) if r2 > 0 else 0.0,
            "rel_err_max": max(x["rel_err"] for x in xs),
            "scale_log2_abs_mean": sum(x["scale_log2_abs_sum"] for x in xs) / n_lr if n_lr else 0.0,
            "scale_log2_abs_max": max(x["scale_log2_abs_max"] for x in xs),
            "scale_zero_mismatch": sum(x["scale_zero_mismatch"] for x in xs)}


def _pool_qe(recs: list[dict], field: str) -> dict:
    xs = [r[field] for r in recs if field in r]
    e2, t2 = sum(x["err2"] for x in xs), sum(x["true2"] for x in xs)
    return {"tensors": len(xs), "rel_err_pooled": (e2 ** 0.5) / (t2 ** 0.5) if t2 > 0 else 0.0,
            "rel_err_max": max((x["rel_err"] for x in xs), default=0.0)}


def _strip(rec: dict) -> dict:
    out = {}
    for k, v in rec.items():
        out[k] = {kk: vv for kk, vv in v.items() if kk not in REC_DROP} if isinstance(v, dict) else v
    return out


def bake(args) -> int:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    bf16, fp8, out = Path(args.bf16_src), Path(args.fp8_ref), Path(args.out)
    if out.exists():
        raise Refused(f"--out {out} exists (a NEW dir is required)")
    dev = torch.device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise Refused(f"--device {args.device} but CUDA is not available")
    cb, wb, wf, cfg_diff = check_sources(bf16, fp8, args.bf16_index_sha256, args.fp8_index_sha256)
    fp8_keys = {k[: -len("_scale_inv")] for k in wf if k.endswith("_scale_inv")}
    hidden, n_layers = int(cb["hidden_size"]), int(cb["num_hidden_layers"])

    edits: dict[str, tuple[int, float, "torch.Tensor", str]] = {}
    alphas_nz: dict[str, float] = {}
    if args.mode == "edited":
        for a in ("control", "control_sha256", "direction", "direction_sha256"):
            if not getattr(args, a):
                raise Refused(f"--mode edited needs --{a.replace('_', '-')}")
        for p, want, what in ((Path(args.control), args.control_sha256, "control"),
                              (Path(args.direction), args.direction_sha256, "direction")):
            got = sha256_file(p)
            if got != want:
                raise Refused(f"{what} sha {got} != pinned {want}")
        alphas = SPRT.load_alphas(json.loads(Path(args.control).read_text()), n_layers)
        dirs = SPRT.load_directions(Path(args.direction), n_layers)
        shapes = SPRT.tensor_shapes(bf16, wb)
        for layer, k, kind in SPRT.plan_targets(wb, shapes, alphas, dirs, hidden):
            if (kind == "fp8") != (k in fp8_keys):
                raise Refused(f"{k}: planned as {kind} but the vendor stores it "
                              f"{'as FP8' if k in fp8_keys else 'unquantized'}")
            edits[k] = (layer, alphas[layer], dirs[layer], kind)
        alphas_nz = {str(k): v for k, v in alphas.items() if v != 0.0}
    elif any(getattr(args, a) for a in ("control", "direction")):
        raise Refused("--mode unedited takes no --control / --direction")

    by_fp8: dict[str, list[str]] = {}
    for k, shard in wf.items():
        by_fp8.setdefault(shard, []).append(k)
    if not args.report_only:
        out.mkdir(parents=True)
        PARTIAL_OUT[:] = [str(out)]
    t0 = time.time()
    fp8_recs, other_recs = [], []
    expected_layout: dict[str, dict[str, tuple[str, list[int]]]] = {}
    vmeta: dict[str, dict] = {}
    for shard, keys in sorted(by_fp8.items()):
        with safe_open(str(fp8 / shard), framework="pt") as fv:
            vmeta[shard] = fv.metadata()
            expected_layout[shard] = {k: (fv.get_slice(k).get_dtype(), list(fv.get_slice(k).get_shape()))
                                      for k in keys}
    # Tensors are routed to the vendor shard the vendor index names for them (a scale_inv may sit in another shard
    # than its weight); a shard is written as soon as every one of its keys has been produced.
    pending: dict[str, dict] = {sh: {} for sh in by_fp8}
    done = 0
    for shard, keys in sorted(by_fp8.items()):
        by_src: dict[str, list[str]] = {}
        for k in keys:
            if not k.endswith("_scale_inv"):
                by_src.setdefault(wb[k], []).append(k)
        with safe_open(str(fp8 / shard), framework="pt") as fv:
            for src_shard, ks in sorted(by_src.items()):
                with safe_open(str(bf16 / src_shard), framework="pt") as fb:
                    for k in sorted(ks):
                        w = fb.get_tensor(k)
                        vt = fv.get_tensor(k)
                        if k in fp8_keys:
                            sk = k + "_scale_inv"
                            with safe_open(str(fp8 / wf[sk]), framework="pt") as fs:
                                vs = fs.get_tensor(sk)
                            if vt.dtype != ARM.FP8 or vs.dtype != torch.float32:
                                raise Refused(f"{k}: vendor dtypes {vt.dtype} / {vs.dtype}, expected e4m3fn / fp32")
                            if list(w.shape) != list(vt.shape) or w.dim() != 2:
                                raise Refused(f"{k}: BF16 shape {list(w.shape)} != vendor {list(vt.shape)}")
                            rec = _fp8_tensor(k, w, vt, vs, edits.get(k), dev, torch)
                            codes, scale = rec.pop("_codes"), rec.pop("_scale")
                            if list(scale.shape) != list(vs.shape):
                                raise Refused(f"{k}: scale shape {list(scale.shape)} != vendor {list(vs.shape)}")
                            if rec["nan_codes"]:
                                raise Refused(f"{k}: {rec['nan_codes']} NaN codes")
                            pending[shard][k], pending[wf[sk]][sk] = codes, scale
                            fp8_recs.append(rec)
                        else:
                            e = edits.get(k)
                            if e is not None and w.dtype != torch.bfloat16:
                                raise Refused(f"{k}: edited reader dtype {w.dtype}, expected bfloat16")
                            new = w if e is None else SPRT.SPR.bake_bf16(w, e[2], e[1])
                            same_shape = list(w.shape) == list(vt.shape)
                            other_recs.append({
                                "key": k, "edited": e is not None, "dtype_src": _st_dtype(w),
                                "dtype_vendor": _st_dtype(vt), "shape_equal": same_shape,
                                "src_equals_vendor": bool(same_shape and w.dtype == vt.dtype and torch.equal(w, vt)),
                                **({"layer": e[0], "alpha": e[1]} if e is not None else {})})
                            pending[shard][k] = new
        for sh in sorted(pending):
            if pending[sh] is not None and set(pending[sh]) == set(by_fp8[sh]):
                if not args.report_only:
                    save_file(pending[sh], str(out / sh), metadata=vmeta[sh])
                pending[sh] = None
                done += 1
                print(f"SHARD {done}/{len(by_fp8)} {sh} keys={len(by_fp8[sh])} t={time.time() - t0:.0f}s", flush=True)
    incomplete = sorted(sh for sh, v in pending.items() if v is not None)
    if incomplete:
        raise Refused(f"shards with keys never produced: {incomplete[:5]}")
    PARTIAL_OUT.clear()

    edited_recs = [r for r in fp8_recs if r["edited"]]
    unedited_recs = [r for r in fp8_recs if not r["edited"]]
    summary = {
        "mode": args.mode, "fp8_tensors": len(fp8_recs), "edited_fp8": len(edited_recs),
        "other_tensors": len(other_recs), "edited_other": sum(1 for r in other_recs if r["edited"]),
        "drift_vs_vendor": {"edited": _pool(edited_recs, "drift_vs_vendor"),
                            "unedited": _pool(unedited_recs, "drift_vs_vendor"),
                            "all": _pool(fp8_recs, "drift_vs_vendor")},
        "baseline_drift_edited_tensors": _pool(edited_recs, "baseline_drift_vs_vendor"),
        "quant_err_ours_vs_bf16": _pool_qe(fp8_recs, "quant_err_ours"),
        "quant_err_vendor_vs_bf16": _pool_qe(fp8_recs, "quant_err_vendor"),
        "other_not_equal_vendor": [r["key"] for r in other_recs if not r["edited"] and not r["src_equals_vendor"]],
        "config_keys_differing": cfg_diff,
        "recipe": {"block": ARM.BLOCK, "scale_inv": "amax/448 fp32", "rounding": "RTN (torch cast, ties to even)",
                   "zero_block": "scale_inv 0, codes 0", "clamp": [-ARM.FP8_MAX, ARM.FP8_MAX]},
    }
    report = {"fp8_tensors": [_strip(r) for r in fp8_recs], "other_tensors": other_recs, "summary": summary}
    if not args.report_only:
        for p in sorted(fp8.iterdir()):
            if p.name in by_fp8 or p.name == INDEX or p.is_dir():
                continue
            os.symlink(p.resolve(), out / p.name)
        (out / INDEX).write_bytes((fp8 / INDEX).read_bytes())
    else:
        out.mkdir(parents=True)
    meta = {"bf16_src": str(bf16), "fp8_ref": str(fp8), "mode": args.mode, "device": str(dev),
            "bf16_index_sha256": args.bf16_index_sha256, "fp8_index_sha256": args.fp8_index_sha256,
            "control_sha256": args.control_sha256, "direction_sha256": args.direction_sha256, "alphas": alphas_nz,
            "tool_sha256": sha256_file(Path(__file__)), "core_sha256": sha256_file(HERE / "bf16arm_core.py"),
            "spr_tool_sha256": sha256_file(HERE / "bake_preattn_glm53_spr.py"),
            "spr_core_sha256": sha256_file(HERE / "spr_core.py"), "torch": torch.__version__,
            "report_only": bool(args.report_only), "shards_written": not args.report_only,
            "elapsed_s": round(time.time() - t0, 1)}
    (out / "bake_report.json").write_text(json.dumps(report, indent=1))
    (out / "bake_meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    if not args.report_only:
        bad = verify(fp8, out, expected_layout)
        if bad:
            print("BAKE VERIFY FAILED: " + "; ".join(bad[:20]))
            return 4
    lines = [f"{sha256_file(p)}  {p.name}" for p in sorted(out.iterdir()) if p.is_file() and not p.is_symlink()]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    dv = summary["drift_vs_vendor"]["all"]
    print(f"BAKE-BF16ARM {'REPORT' if args.report_only else 'DONE'} mode={args.mode} fp8={len(fp8_recs)} "
          f"edited_fp8={len(edited_recs)} other={len(other_recs)} identical_frac={dv.get('codes_identical_frac')} "
          f"rel_err_pooled={dv.get('rel_err_pooled')} other_not_equal_vendor={len(summary['other_not_equal_vendor'])}")
    return 0


def _fp8_tensor(k, w, vt, vs, edit, dev, torch) -> dict:
    w32 = w.to(dev).float()
    vt_d, vs_d = vt.to(dev), vs.to(dev)
    codes0, s0 = ARM.quant_rtn_block(w32)
    rec = {"key": k, "edited": edit is not None, "shape": list(w.shape),
           "quant_err_vendor": ARM.quant_err(w32, vt_d, vs_d)}
    if edit is None:
        codes, s = codes0, s0
        target = w32
    else:
        layer, a, d, _kind = edit
        d = d.to(dev)
        we = ARM.edit_fp32(w32, d, a)
        codes, s = ARM.quant_rtn_block(we)
        target = we
        wq, wq0, wv = ARM.dequant(codes, s), ARM.dequant(codes0, s0), ARM.dequant(vt_d, vs_d)
        rec.update({"layer": layer, "alpha": a,
                    "baseline_drift_vs_vendor": ARM.drift(codes0, s0, vt_d, vs_d),
                    "m1_vs_own_unedited": ARM.ref_stats(wq, wq0, d, a),
                    "m1_vs_vendor": ARM.ref_stats(wq, wv, d, a),
                    "m1_vs_exact_bf16": ARM.ref_stats(wq, w32, d, a)})
    rec["drift_vs_vendor"] = ARM.drift(codes, s, vt_d, vs_d)
    rec["quant_err_ours"] = ARM.quant_err(target, codes, s)       # against the exact fp32 target (edited or not)
    rec["nan_codes"] = ARM.nan_codes(codes)
    rec["_codes"], rec["_scale"] = codes.cpu(), s.cpu()
    return rec


def verify(fp8: Path, out: Path, expected_layout: dict) -> list[str]:
    """Headers of every written shard equal the vendor's layout; index byte-identical; other files symlinks."""
    from safetensors import safe_open

    bad = []
    for shard, layout in sorted(expected_layout.items()):
        p = out / shard
        if p.is_symlink() or not p.is_file():
            bad.append(f"{shard}: not a regular file")
            continue
        with safe_open(str(p), framework="pt") as f:
            ks = set(f.keys())
            if ks != set(layout):
                bad.append(f"{shard}: key set differs from the vendor shard")
                continue
            for k, (dt, shp) in layout.items():
                sl = f.get_slice(k)
                if sl.get_dtype() != dt or list(sl.get_shape()) != shp:
                    bad.append(f"{k}: {sl.get_dtype()} {list(sl.get_shape())} != vendor {dt} {shp}")
    for p in sorted(fp8.iterdir()):
        if p.name in expected_layout or p.name == INDEX or p.is_dir():
            continue
        q = out / p.name
        if not q.is_symlink() or Path(os.readlink(q)).resolve() != p.resolve():
            bad.append(f"{p.name}: expected a symlink to the vendor file")
    if (out / INDEX).read_bytes() != (fp8 / INDEX).read_bytes():
        bad.append("index json differs from the vendor's")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for a in ("--bf16-src", "--bf16-index-sha256", "--fp8-ref", "--fp8-index-sha256", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--mode", required=True, choices=("edited", "unedited"))
    for a in ("--control", "--control-sha256", "--direction", "--direction-sha256"):
        ap.add_argument(a, default=None)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    PARTIAL_OUT.clear()
    try:
        return bake(args)
    except Refused as e:
        tail = (f" (--out {PARTIAL_OUT[0]} is PARTIAL: quarantine it; re-run with a fresh --out)"
                if PARTIAL_OUT else "")
        print(f"BAKE REFUSED: {e}{tail}")
        return 2


if __name__ == "__main__":
    sys.exit(main())

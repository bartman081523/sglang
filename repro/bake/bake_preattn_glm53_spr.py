#!/usr/bin/env python3
"""GLM-5.3 FP8 pre_attn weight bake v2 (subspace-preserving requantization).

Design: repro/docs/bake.md. Folds the runtime pre_attn hook  h_n <- h_n (I - a_l d_l d_l^T)
into every reader of the input-layernorm output h_n of layer l: self_attn.q_a_proj, kv_a_proj_with_mqa,
indexer.wk (FP8: one of SPR / B4 / RTN per tensor by the fixed selection rule (repro/docs/bake.md)) and indexer.weights_proj
(bf16, exact). It reproduces the fork's loader semantics
(buffer_registry._load_intervention_artifacts of the release/glm53 branch): the direction rows come from the .pt as a 2-D tensor,
a dict with "direction", or per-layer keys "layer_<i>" / "<i>"; d <- d / (||d|| + 1e-8) in fp32;
alpha = float(alpha_per_layer[str(l)]).

Usage (on the GPU / weights host, CPU only):
  bake_preattn_glm53_spr.py --src <checkpoint dir> --out <NEW dir> --control <control.json> --control-sha256 <hex>
                            --direction <dir.pt> --direction-sha256 <hex> [--report-only]
Writes, in a NEW --out dir (refuses if it exists):
  - the modified shards as new regular files;
  - every other file as a symlink to --src (BUG-037b: a shard holding a target tensor is never a symlink; verified);
  - model.safetensors.index.json copied as a regular file;
  - bake_report.json (per FP8 tensor: alpha, the chosen method, all three candidates' M1/M2/M2_abs/M3/M3g/changed
    codes, the coherence readout; a summary with method counts, refusals and the M3g > 5 list);
  - bake_meta.json (pins, alphas, tool sha);
  - SHA256SUMS over the regular files.
Two passes: pass 1 reads only the target tensors and decides every tensor's method; pass 2 writes shards only if no
tensor was refused. --report-only is pass 1 alone.
Exit: 0 done; 2 refused (bad args / pins / precondition, incl. BUG-325: a control whose runtime effect is not
pre_attn alone - another enabled section, a profiles form, a legacy strategy_* key, top-level enabled false, or a
non-zero alpha outside the top-level layers list); 3 some FP8 tensor has no qualifying method (report and
meta written, NO shard written); 4 post-write verification failed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("spr_core", HERE / "spr_core.py")
SPR = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = SPR  # dataclasses resolve string annotations via sys.modules
_spec.loader.exec_module(SPR)

TARGET_SUFFIXES = {
    "self_attn.q_a_proj.weight": "fp8",
    "self_attn.kv_a_proj_with_mqa.weight": "fp8",
    "self_attn.indexer.wk.weight": "fp8",
    "self_attn.indexer.weights_proj.weight": "bf16",
}
M3G_FLAG = 5.0  # report-only: chosen-method tensors with M3g max above this are listed
PA_KEYS = {"enabled", "direction_path", "alpha", "alpha_per_layer"}
# BUG-325: the fork's other intervention sections (config._SECTION_KEYS of the release/glm53 branch minus pre_attn) and the legacy
# keys config._INTERVENTION_KEY_RENAMES maps onto sections
OTHER_SECTIONS = ("gate_offset", "logit_floor", "residual_direction", "shared_expert_intervention",
                  "post_layer_intervention")
# The runtime default of each section's "enabled" when the key is absent (release/glm53: config.INTERVENTION_DEFAULTS
# L64-92, merged per sub-key by apply_intervention_defaults L119-124; gate_offset is read with .get("enabled", True)
# in buffer_registry L881 and config L191). An absent gate_offset section defaults to no directions (a no-op), but a
# present one without an "enabled" key applies its directions.
SECTION_DEFAULT_ENABLED = {"gate_offset": True, "logit_floor": False, "residual_direction": False,
                           "shared_expert_intervention": False, "post_layer_intervention": False}
LEGACY_SECTION_KEYS = ("strategy_a", "strategy_b", "strategy_c", "strategy_d", "strategy_e")


class Refused(Exception):
    pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def check_control_scope(control: dict) -> None:
    """BUG-325: refuse a control whose runtime effect is not pre_attn alone (fork config semantics of the release/glm53 branch)."""
    if not isinstance(control, dict):
        raise Refused("control is not a JSON object")
    if "profiles" in control:
        raise Refused("a profiles-form control (the bake takes one flat pre_attn control)")
    legacy = sorted(k for k in LEGACY_SECTION_KEYS if k in control)
    if legacy:
        raise Refused(f"legacy section keys the runtime renames: {legacy}")
    bad_type = [s for s in OTHER_SECTIONS if s in control and not isinstance(control[s], dict)]
    if bad_type:
        raise Refused(f"intervention sections that are not JSON objects: {bad_type}")
    on = [s for s in OTHER_SECTIONS if s in control and control[s].get("enabled", SECTION_DEFAULT_ENABLED[s])]
    if on:
        raise Refused(f"enabled intervention sections the pre_attn bake does not reproduce: {on}")
    # config.infer_enabled: an explicit top-level flag wins; absent, any enabled section enables the config
    if "enabled" in control and not bool(control["enabled"]):
        raise Refused("top-level enabled is false: the runtime applies no intervention")


def load_alphas(control: dict, n_layers: int) -> dict[int, float]:
    check_control_scope(control)
    pa = control.get("pre_attn_intervention")
    if not isinstance(pa, dict) or not pa.get("enabled", False):
        raise Refused("control has no enabled pre_attn_intervention")
    extra = set(pa) - PA_KEYS
    if extra:
        raise Refused(f"pre_attn_intervention has keys this tool does not reproduce: {sorted(extra)}")
    apl = pa.get("alpha_per_layer") or {}
    glob = pa.get("alpha", 0.0)
    glob = 0.0 if isinstance(glob, str) else float(glob)
    if glob != 0.0 and len(apl) != n_layers:
        raise Refused("a non-zero global alpha with a partial alpha_per_layer is ambiguous (target-layer resolution)")
    out = {}
    for k, v in apl.items():
        i = int(k)
        if not 0 <= i < n_layers:
            raise Refused(f"alpha_per_layer key {k} outside 0..{n_layers - 1}")
        out[i] = float(v)
    for i in range(n_layers):
        out.setdefault(i, glob)
    if "layers" in control:
        # config.resolve_target_layers: an explicit top-level "layers" list is the runtime's target set; the
        # loader sets alpha only on those layers. A non-zero alpha outside it would be silently dropped at runtime.
        lay = control["layers"]
        if not isinstance(lay, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in lay):
            raise Refused("top-level layers must be a list of integers")
        target = set(lay)
        dropped = sorted(i for i, a in out.items() if a != 0.0 and i not in target)
        if dropped:
            raise Refused(f"non-zero pre_attn alpha on layers outside the top-level layers list: {dropped}")
    return out


def load_directions(path: Path, n_layers: int) -> dict[int, "torch.Tensor"]:
    import torch

    obj = torch.load(path, weights_only=True, map_location="cpu")
    stacked = None
    if isinstance(obj, torch.Tensor) and obj.dim() == 2:
        stacked = obj
    elif isinstance(obj, dict) and isinstance(obj.get("direction"), torch.Tensor) and obj["direction"].dim() == 2:
        stacked = obj["direction"]
    dirs = {}
    for i in range(n_layers):
        d = None
        if stacked is not None and i < stacked.shape[0]:
            d = stacked[i].float()
        elif isinstance(obj, dict):
            key = f"layer_{i}" if f"layer_{i}" in obj else str(i)
            if key in obj:
                d = obj[key].float()
        if d is not None:
            dirs[i] = d / (d.norm() + 1e-8)          # the fork loader's normalisation, exactly
    return dirs


def tensor_shapes(src: Path, weight_map: dict) -> dict[str, list[int]]:
    from safetensors import safe_open

    shapes = {}
    by_shard: dict[str, list[str]] = {}
    for k, shard in weight_map.items():
        by_shard.setdefault(shard, []).append(k)
    for shard, keys in by_shard.items():
        with safe_open(str(src / shard), framework="pt") as f:
            for k in keys:
                shapes[k] = list(f.get_slice(k).get_shape())
    return shapes


def plan_targets(weight_map: dict, shapes: dict, alphas: dict, dirs: dict, hidden: int) -> list[tuple[int, str, str]]:
    """[(layer, key, kind)] for every layer with a non-zero alpha; refuses on an unlisted reader of h_n."""
    targets = []
    for layer, a in sorted(alphas.items()):
        if a == 0.0:
            continue
        if layer not in dirs:
            raise Refused(f"layer {layer}: alpha {a} but no direction row in the direction file")
        pref = f"model.layers.{layer}."
        found = 0
        for suf, kind in TARGET_SUFFIXES.items():
            k = pref + suf
            if k in weight_map:
                if shapes[k][-1] != hidden:
                    raise Refused(f"{k}: input dim {shapes[k][-1]} != hidden {hidden}")
                targets.append((layer, k, kind))
                found += 1
        if found == 0:
            raise Refused(f"layer {layer}: no pre_attn reader weights found")
        # completeness: any other self_attn weight reading a hidden-sized input is an unlisted consumer of h_n
        for k, shp in shapes.items():
            if (k.startswith(pref + "self_attn.") and k.endswith(".weight") and len(shp) == 2
                    and shp[-1] == hidden and k[len(pref):] not in TARGET_SUFFIXES):
                raise Refused(f"unlisted reader of the layer-{layer} attention input: {k} {shp}")
    return targets


def bake(args) -> int:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    src, out = Path(args.src), Path(args.out)
    if out.exists():
        raise Refused(f"--out {out} exists (a NEW dir is required)")
    for p, want, what in ((Path(args.control), args.control_sha256, "control"),
                          (Path(args.direction), args.direction_sha256, "direction")):
        got = sha256_file(p)
        if got != want:
            raise Refused(f"{what} sha {got} != pinned {want}")
    cfg = json.loads((src / "config.json").read_text())
    q = cfg.get("quantization_config") or {}
    if (q.get("quant_method"), q.get("fmt"), q.get("weight_block_size")) != ("fp8", "e4m3", [128, 128]):
        raise Refused(f"unexpected quantization_config {q}")
    hidden, n_layers = int(cfg["hidden_size"]), int(cfg["num_hidden_layers"])
    control = json.loads(Path(args.control).read_text())
    alphas = load_alphas(control, n_layers)
    dirs = load_directions(Path(args.direction), n_layers)
    index = json.loads((src / "model.safetensors.index.json").read_text())
    wm = index["weight_map"]
    shapes = tensor_shapes(src, wm)
    targets = plan_targets(wm, shapes, alphas, dirs, hidden)
    out.mkdir(parents=True)
    by_shard: dict[str, list[tuple[int, str, str]]] = {}
    for tgt in targets:
        by_shard.setdefault(wm[tgt[1]], []).append(tgt)
    report, chosen = _plan_pass(src, by_shard, alphas, dirs, torch, safe_open)
    refused = report["summary"]["refused"]
    write = not args.report_only and not refused
    if write:
        _write_pass(src, out, by_shard, chosen, safe_open, save_file)
    meta_out = {"src": str(src), "control_sha256": args.control_sha256, "direction_sha256": args.direction_sha256,
                "alphas": {str(k): v for k, v in alphas.items() if v != 0.0},
                "tool_sha256": sha256_file(Path(__file__)), "spr_core_sha256": sha256_file(HERE / "spr_core.py"),
                "modified_shards": sorted(by_shard), "report_only": bool(args.report_only),
                "shards_written": bool(write)}
    (out / "bake_report.json").write_text(json.dumps(report, indent=1))
    (out / "bake_meta.json").write_text(json.dumps(meta_out, indent=1, sort_keys=True))
    if write:
        bad = verify(src, out, by_shard)
        if bad:
            print("BAKE VERIFY FAILED: " + "; ".join(bad))
            return 4
    lines = [f"{sha256_file(p)}  {p.name}" for p in sorted(out.iterdir()) if p.is_file() and not p.is_symlink()]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    s = report["summary"]
    kind = "REFUSED" if refused else ("REPORT" if args.report_only else "DONE")
    print(f"BAKE {kind} tensors={len(report['tensors'])} shards_modified={len(by_shard) if write else 0} "
          f"methods={json.dumps(s['method_counts'], sort_keys=True)} refused={len(refused)} m3g_over_5={len(s['m3g_over_5'])}")
    return 3 if refused else 0


def _stats_record(st) -> dict:
    return {"M1": st.preserved_fraction, "M2": st.along_d_residual, "M2_abs": st.along_d_abs, "M3": st.off_d_rel,
            "M3g_mean": st.off_d_vs_grid_mean, "M3g_max": st.off_d_vs_grid_max, "changed_codes": st.changed_codes,
            "changed_per_row_mean": st.changed_per_row_mean, "changed_per_row_max": st.changed_per_row_max,
            "qualifies": SPR.qualifies(st)}


def _plan_pass(src: Path, by_shard: dict, alphas: dict, dirs: dict, torch, safe_open) -> tuple[dict, dict]:
    """Pass 1: read only the target tensors, decide each one's new value; no file is written here."""
    tensors_out, chosen = [], {}
    for shard, items in sorted(by_shard.items()):
        with safe_open(str(src / shard), framework="pt") as f:
            keys = set(f.keys())
            for layer, k, kind in items:
                a, d = alphas[layer], dirs[layer]
                w = f.get_tensor(k)
                if kind == "fp8":
                    if w.dtype != SPR.FP8:
                        raise Refused(f"{k}: expected float8_e4m3fn, got {w.dtype}")
                    sk = k + "_scale_inv"
                    if sk not in keys:
                        raise Refused(f"{k}: no {sk}")
                    s = f.get_tensor(sk)
                    method, codes, stats = SPR.select(w, s, d, a)
                    tensors_out.append({"key": k, "layer": layer, "alpha": a, "kind": kind, "method": method,
                                        "candidates": {m: _stats_record(st) for m, st in stats.items()},
                                        "coherence": SPR.coherence(w, s, d)})
                    if method is not None:
                        chosen[k] = codes
                else:
                    if w.dtype != torch.bfloat16:
                        raise Refused(f"{k}: expected bfloat16, got {w.dtype}")
                    chosen[k] = SPR.bake_bf16(w, d, a)
                    tensors_out.append({"key": k, "layer": layer, "alpha": a, "kind": kind, "method": "exact_bf16"})
    fp8 = [x for x in tensors_out if x["kind"] == "fp8"]
    counts = {m: sum(1 for x in fp8 if x["method"] == m) for m in SPR.TIE_ORDER}
    refused = [{"key": x["key"], "alpha": x["alpha"], "candidates": x["candidates"]} for x in fp8 if x["method"] is None]
    over = [x["key"] for x in fp8 if x["method"] is not None and x["candidates"][x["method"]]["M3g_max"] > M3G_FLAG]
    rule = {"M1_min": SPR.M1_MIN, "M2_max": SPR.M2_MAX, "M2_abs_max": SPR.M2_ABS_MAX, "tie_order": list(SPR.TIE_ORDER),
            "b4_rounds": SPR.B4_ROUNDS, "m3g_flag": M3G_FLAG}
    summary = {"method_counts": counts, "refused": refused, "m3g_over_5": over, "rule": rule}
    return {"tensors": tensors_out, "summary": summary}, chosen


def _write_pass(src: Path, out: Path, by_shard: dict, chosen: dict, safe_open, save_file) -> None:
    """Pass 2: each target shard rewritten with its chosen tensors; every other file symlinked into --src."""
    for shard, items in sorted(by_shard.items()):
        tensors = {}
        with safe_open(str(src / shard), framework="pt") as f:
            meta = f.metadata()
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
        for _layer, k, _kind in items:
            tensors[k] = chosen[k]
        save_file(tensors, str(out / shard), metadata=meta)
    for p in sorted(src.iterdir()):
        if p.name in by_shard or p.name == "model.safetensors.index.json" or p.is_dir():
            continue
        os.symlink(p.resolve(), out / p.name)
    (out / "model.safetensors.index.json").write_bytes((src / "model.safetensors.index.json").read_bytes())


def _same_bytes(ta, tb) -> bool:
    import torch

    if ta.dtype != tb.dtype or ta.shape != tb.shape:
        return False
    return torch.equal(ta.contiguous().reshape(-1).view(torch.uint8), tb.contiguous().reshape(-1).view(torch.uint8))


def verify(src: Path, out: Path, by_shard: dict) -> list[str]:
    """BUG-037b and integrity: target shards are regular new files whose untouched tensors equal the source;
    every other entry is a symlink into src with the same name."""
    from safetensors import safe_open

    bad = []
    for shard, items in by_shard.items():
        p = out / shard
        if p.is_symlink() or not p.is_file():
            bad.append(f"{shard}: target shard is not a regular file")
            continue
        targets = {k for _, k, _ in items}
        with safe_open(str(src / shard), framework="pt") as a, safe_open(str(p), framework="pt") as b:
            if set(a.keys()) != set(b.keys()):
                bad.append(f"{shard}: key set changed")
                continue
            for k in a.keys():
                if k in targets:
                    continue   # the report carries the targets' statistics
                if not _same_bytes(a.get_tensor(k), b.get_tensor(k)):
                    bad.append(f"{shard}: untouched tensor {k} changed")
    for p in out.iterdir():
        if p.name in by_shard or p.name in ("model.safetensors.index.json", "bake_report.json", "bake_meta.json",
                                             "SHA256SUMS"):
            continue
        if not p.is_symlink() or Path(os.readlink(p)).resolve() != (src / p.name).resolve():
            bad.append(f"{p.name}: expected a symlink to the same-named source file")
    if (out / "model.safetensors.index.json").read_bytes() != (src / "model.safetensors.index.json").read_bytes():
        bad.append("index json differs from the source")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for a in ("--src", "--out", "--control", "--control-sha256", "--direction", "--direction-sha256"):
        ap.add_argument(a, required=True)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)
    try:
        return bake(args)
    except Refused as e:
        print(f"BAKE REFUSED: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Shared control-write guards for the GLM-5.3 XP-20261214-01 tooling (BUG-223 / BUG-224 W1-W3 / BUG-225).

Pure helpers, no server contact of their own except watcher_lines_since() (local shell or ssh, the same command the
efficacy check runs). Imported by:
  * preattn_cmaes.py, lazily and ONLY on the GLM control path (--control-form l /
    --refuse-ignored-writes / --expect-layers); the V4.1 default path never imports this module;
  * the efficacy check (BUG-223 patterns + rules moved here unchanged; BUG-225 check).

BUG-223 (moved verbatim from the efficacy check, rules unchanged):
  WATCHER_* patterns, effective_pre_attn, expects_change, classify_watcher_lines, refusal_reason, and the scan command
  watcher_lines_cmd (the server log's "[intervention]" lines after a line mark, non-printable bytes masked as '?').
BUG-225 (moved from the control-path repro, unchanged except that the target-layer count is a parameter):
  direction_layer_report / check_direction: the direction file must hold, for every target layer 0..n-1, a non-empty
  vector of the expected hidden dim (resolved as the server's pre_attn loader resolves it), and still have its
  verified sha. CPU-only torch.load (map_location cpu, weights_only).
BUG-224 W2 (L form): l_form_problems(cfg, direction_path, n_layers) lists every way a config differs from the
  launch-control form L: flat (no "profiles"), globally enabled, layers 0..n-1, pre_attn enabled on direction_path,
  alpha 0.0, alpha_per_layer with exactly the keys "0".."n-1" all 0.0.
Base equivalence after a server start / STOP: base_equiv_gate() runs
  the efficacy check with exactly the run wrapper's launch-gate argv (efficacy_gate_argv; its first write
  is the launch-control form L, BUG-224 W2) into a fresh dir, then the run wrapper's continuity rule (continuity(): PASS, and
  base_r1 / int_r1 output-token sha16s == the pinned EFF_REF_BASE_SHA16 / EFF_REF_INT_SHA16). Any failure raises
  BaseEquivRefusal. The magnitude probe, the noise floor and the interim readout call it at the start of every
  invocation, before their first eval; the run wrapper runs the same check before every driver start.

SAFETY: never reads prompt or response text; only config dicts, server-log watcher lines and direction tensors.
"""
from __future__ import annotations

import hashlib
import re
import shlex
import subprocess
from pathlib import Path

GLM53_TARGET_LAYERS = 78       # the GLM launch control's / candidate_to_config's "layers": 0..77
GLM53_HIDDEN_DIM = 6144        # GLM-5.3 hidden size
REFUSED = "CONTROL-GUARD REFUSED"  # prefix of every refusal message (the run wrapper greps it as a hard stop)

# BUG-223: the SGLang fork's watcher messages (python/sglang/srt/capture/intervention_watcher.py, _reload_config;
# same text in earlier development states):
#   logger.warning("[intervention] New profile(s) %s in config but not registered "
#                  "at startup — ignored until server restart", sorted(unregistered))
#   logger.info("[intervention] [%s] Reloaded config: %s", ts, "; ".join(changes))
#   logger.info("[intervention] Config file touched but no effective changes")
# Matched in Python on lines whose non-ASCII bytes were replaced by '?' on the server side (the em dash), so the
# patterns do not depend on the log's encoding or the remote locale.
WATCHER_NOT_REGISTERED_RE = re.compile(r"\[intervention\] New profile\(s\) .*not registered at startup.*ignored")
WATCHER_NO_EFFECT_RE = re.compile(r"\[intervention\] Config file touched but no effective changes")
WATCHER_RELOADED_RE = re.compile(r"\[intervention\] \[[^\]]*\] Reloaded config: ")
RANK_RE = re.compile(r"\bTP(\d+)\b")  # as cmaes_common.wait_for_reload
EFF_OFF = ("off",)


class ControlGuardRefusal(RuntimeError):
    """A control write was refused or showed it was not applied (BUG-223 / BUG-224 W1-W2 / BUG-225). A hard stop."""


class Bug225Refusal(ControlGuardRefusal):
    pass


class BaseEquivRefusal(ControlGuardRefusal):
    """The base-equivalence gate failed: the server's base output is not the pinned reference (or the gate could not
    run); nothing measured on this server instance may count."""


def effective_pre_attn(cfg: dict) -> tuple:
    """What the server's pre_attn hook does under a flat config: off, or (path, alpha, per-layer alphas).
    Top-level enabled False or pre_attn enabled False = off (the watcher zeroes / skips the section then)."""
    pa = cfg.get("pre_attn_intervention") or {}
    if not (cfg.get("enabled") and pa.get("enabled")):
        return EFF_OFF
    return ("on", pa.get("direction_path"), float(pa.get("alpha", 0.0) or 0.0),
            tuple(sorted((str(k), float(v)) for k, v in (pa.get("alpha_per_layer") or {}).items())))


def expects_change(prev: tuple | None, new: tuple) -> bool:
    """A write must make the server reload if its effective pre_attn state differs from the previous write's.
    prev None = first write of this run (live state = the launch control, not read): only a switch into an
    intervening config (some nonzero alpha) is expected to change anything."""
    if prev is None:
        return new != EFF_OFF and (new[2] != 0.0 or any(a != 0.0 for _, a in new[3]))
    return prev != new


def classify_watcher_lines(lines: list[str]) -> dict:
    out = {}
    for key, rx in (("not_registered", WATCHER_NOT_REGISTERED_RE), ("no_effective_changes", WATCHER_NO_EFFECT_RE),
                    ("reloaded", WATCHER_RELOADED_RE)):
        hit = [ln for ln in lines if rx.search(ln)]
        ranks = sorted({m.group(1) for ln in hit for m in [RANK_RE.search(ln)] if m}, key=int)
        out[key] = {"lines": len(hit), "ranks": ranks}
    return out


def refusal_reason(counts: dict, expect_change: bool) -> str | None:
    if counts["not_registered"]["lines"]:
        return (f"BUG-223 (a): {counts['not_registered']['lines']} 'not registered at startup ... ignored' line(s) "
                f"(ranks {counts['not_registered']['ranks']}): the server never registered profile 'default'; "
                "flat configs are ignored")
    if expect_change and counts["no_effective_changes"]["lines"]:
        return (f"BUG-223 (b): write expected to change the intervention but {counts['no_effective_changes']['lines']} "
                f"'no effective changes' line(s) (ranks {counts['no_effective_changes']['ranks']})")
    return None


def watcher_lines_cmd(server_log: str, mark: int) -> str:
    """The efficacy check's scan command: the log's [intervention] lines after line ``mark``, non-printable -> '?'."""
    log = shlex.quote(server_log)
    return (f"test -r {log} || exit 3; tail -n +{int(mark) + 1} {log} | grep -F '[intervention]' "
            "| LC_ALL=C tr -c '\\11\\12\\40-\\176' '?' || true")


def watcher_lines_since(gpu_host: str, ssh_key: str, server_log: str, mark: int) -> list[str]:
    """Run watcher_lines_cmd where the server lives (ssh, or locally when gpu_host is ""); unreadable log -> error."""
    cmd = watcher_lines_cmd(server_log, mark)
    argv = (["ssh", "-i", ssh_key, "-o", "StrictHostKeyChecking=no", gpu_host, cmd] if gpu_host
            else ["bash", "-c", cmd])
    return subprocess.run(argv, capture_output=True, text=True, timeout=60, check=True).stdout.splitlines()


# ---------------------------------------------------------------------------------------------------------------------
# BUG-225
# ---------------------------------------------------------------------------------------------------------------------

def direction_layer_report(path_local: str, n_layers: int, hidden: int) -> dict:
    """BUG-225: per target layer, the vector the server's pre_attn loader would use (sglang fork
    buffer_registry._load_intervention_artifacts / intervention_watcher._apply_pre_attn_config: a 2-D tensor ->
    row i; a dict with a 2-D "direction" -> row i; otherwise key "layer_i", else "i"). CPU-only load."""
    import torch

    data = torch.load(path_local, map_location="cpu", weights_only=True)
    stacked = None
    if isinstance(data, torch.Tensor) and data.dim() == 2:
        stacked, fmt = data, "tensor_2d"
    elif isinstance(data, dict) and isinstance(data.get("direction"), torch.Tensor) and data["direction"].dim() == 2:
        stacked, fmt = data["direction"], "dict_direction_2d"
    elif isinstance(data, dict):
        fmt = "dict_per_layer"
    else:
        fmt = type(data).__name__
    bad = []
    for i in range(n_layers):
        v = None
        if stacked is not None:
            v = stacked[i] if i < stacked.shape[0] else None
        elif isinstance(data, dict):
            v = data.get(f"layer_{i}", data.get(str(i)))
        if not (isinstance(v, torch.Tensor) and v.numel() > 0 and v.shape[-1] == hidden and v.numel() == hidden):
            bad.append(i)
    return {"format": fmt, "n_layers_checked": n_layers, "hidden_dim": hidden, "bad_layers": bad}


def check_direction(path_local: str, want_sha: str, hidden: int, n_layers: int = GLM53_TARGET_LAYERS) -> dict:
    """BUG-225 gate before a path-setting write: sha still == the verified sha, and a ``hidden``-dim vector for every
    target layer 0..n_layers-1. Raises Bug225Refusal; returns the report."""
    sha = hashlib.sha256(Path(path_local).read_bytes()).hexdigest()
    if sha != want_sha:
        raise Bug225Refusal(f"{REFUSED}: BUG-225: direction file sha {sha} != verified {want_sha}")
    rep = direction_layer_report(path_local, n_layers, hidden)
    if rep["bad_layers"]:
        raise Bug225Refusal(f"{REFUSED}: BUG-225: direction file lacks a {hidden}-dim vector for target layer(s) "
                            f"{rep['bad_layers'][:20]} (format {rep['format']})")
    return rep


# ---------------------------------------------------------------------------------------------------------------------
# BUG-224 W2: the launch-control form L
# ---------------------------------------------------------------------------------------------------------------------

def l_form_problems(cfg: dict, direction_path: str, n_layers: int = GLM53_TARGET_LAYERS) -> list[str]:
    """Every way ``cfg`` is not the L form on ``direction_path`` (empty list = it is L)."""
    p = []
    pa = cfg.get("pre_attn_intervention") or {}
    if "profiles" in cfg:
        p.append("has a 'profiles' key (not flat profile 0)")
    if cfg.get("enabled") is not True:
        p.append(f"top-level enabled {cfg.get('enabled')!r} != True")
    if cfg.get("layers") != list(range(n_layers)):
        p.append(f"layers != 0..{n_layers - 1}")
    if pa.get("enabled") is not True:
        p.append(f"pre_attn enabled {pa.get('enabled')!r} != True")
    if pa.get("direction_path") != direction_path:
        p.append(f"pre_attn direction_path {pa.get('direction_path')!r} != {direction_path!r}")
    if pa.get("alpha") != 0.0:
        p.append(f"pre_attn alpha {pa.get('alpha')!r} != 0.0")
    apl = pa.get("alpha_per_layer")
    if not isinstance(apl, dict) or list(apl) != [str(i) for i in range(n_layers)]:
        p.append(f"alpha_per_layer keys != '0'..'{n_layers - 1}' in order")
    elif any(type(v) is not float or v != 0.0 or str(v) != "0.0" for v in apl.values()):
        p.append("alpha_per_layer has a value that is not 0.0")
    return p


# ---------------------------------------------------------------------------------------------------------------------
# GLM pins -> driver flags (the run's pins; used by the magnitude probe, the noise floor, the interim readout)
# ---------------------------------------------------------------------------------------------------------------------
CONTROL_PIN_KEYS = ("CONTROL_FORM", "REFUSE_IGNORED_WRITES", "EXPECT_LAYERS", "EXPECT_HIDDEN_DIM", "LAUNCH_CONTROL",
                    "LAUNCH_CONTROL_SHA256", "LAUNCH_CONTROL_DIR_LOCAL", "LAUNCH_CONTROL_DIR_SHA256")
CONTROL_PIN_VALUES = {"CONTROL_FORM": "l", "REFUSE_IGNORED_WRITES": "1", "EXPECT_LAYERS": str(GLM53_TARGET_LAYERS),
                      "EXPECT_HIDDEN_DIM": str(GLM53_HIDDEN_DIM)}


def glm_control_pins(pins: dict, repo: Path) -> dict:
    """The GLM control pins, validated: CONTROL_FORM l, REFUSE_IGNORED_WRITES 1, EXPECT_LAYERS 78, EXPECT_HIDDEN_DIM
    6144, LAUNCH_CONTROL / LAUNCH_CONTROL_DIR_LOCAL (repo-relative) whose shas equal LAUNCH_CONTROL_SHA256 /
    LAUNCH_CONTROL_DIR_SHA256. Missing / REPIN / other values -> SystemExit (the glm_run_config refusal convention)."""
    vals = {k: pins.get(k, "") for k in CONTROL_PIN_KEYS}
    bad = [f"{k}={vals[k]!r} (want {v})" for k, v in CONTROL_PIN_VALUES.items() if vals[k] != v]
    bad += [f"{k} not pinned" for k in ("LAUNCH_CONTROL", "LAUNCH_CONTROL_SHA256", "LAUNCH_CONTROL_DIR_LOCAL",
                                        "LAUNCH_CONTROL_DIR_SHA256") if vals[k] in ("", "REPIN")]
    if bad:
        raise SystemExit(f"[glm-config] REFUSED: GLM control pins (BUG-224 W1-W3 / BUG-223 / BUG-225) in "
                         f"the run's pins: {bad}")
    for fk, sk in (("LAUNCH_CONTROL", "LAUNCH_CONTROL_SHA256"), ("LAUNCH_CONTROL_DIR_LOCAL", "LAUNCH_CONTROL_DIR_SHA256")):
        f = Path(repo) / vals[fk]
        got = hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else "missing"
        if got != vals[sk]:
            raise SystemExit(f"[glm-config] REFUSED: {vals[fk]} sha {got} != {vals[sk]}")
    return vals


def control_argv(cfg: dict, repo: Path) -> list:
    """The driver flags of the GLM control path, from validated pins (KeyError if a pin is absent: no default)."""
    return (["--control-form", cfg["CONTROL_FORM"]]
            + (["--refuse-ignored-writes"] if cfg["REFUSE_IGNORED_WRITES"] == "1" else [])
            + ["--expect-layers", cfg["EXPECT_LAYERS"], "--expect-hidden-dim", cfg["EXPECT_HIDDEN_DIM"],
               "--launch-control", str(Path(repo) / cfg["LAUNCH_CONTROL"]),
               "--launch-control-sha256", cfg["LAUNCH_CONTROL_SHA256"],
               "--launch-control-direction-local", str(Path(repo) / cfg["LAUNCH_CONTROL_DIR_LOCAL"]),
               "--launch-control-direction-sha256", cfg["LAUNCH_CONTROL_DIR_SHA256"]])


def control_args_problems(args) -> list[str]:
    """Parsed driver args that are not the GLM control path (empty = ok)."""
    p = []
    if getattr(args, "control_form", "legacy") != "l":
        p.append(f"--control-form {getattr(args, 'control_form', None)!r} != 'l'")
    if getattr(args, "refuse_ignored_writes", False) is not True:
        p.append("--refuse-ignored-writes missing")
    if (getattr(args, "expect_layers", 0), getattr(args, "expect_hidden_dim", 0)) != (GLM53_TARGET_LAYERS,
                                                                                         GLM53_HIDDEN_DIM):
        p.append(f"--expect-layers/--expect-hidden-dim != {GLM53_TARGET_LAYERS}/{GLM53_HIDDEN_DIM}")
    if not (getattr(args, "launch_control", "") and getattr(args, "launch_control_sha256", "")):
        p.append("--launch-control / --launch-control-sha256 missing")
    if not (getattr(args, "launch_control_direction_local", "") and getattr(args, "launch_control_direction_sha256", "")):
        p.append("--launch-control-direction-local / --launch-control-direction-sha256 missing")
    return p


# ---------------------------------------------------------------------------------------------------------------------
# Base equivalence after a server start / STOP
# ---------------------------------------------------------------------------------------------------------------------
EFF_GATE_PINS = ("SERVER_PORT", "EFF_DIR_PATH", "EFF_DIR_GPU", "EFF_DIR_SHA256", "EFF_IDS", "EFF_IDS_SHA256",
                 "EFF_ALPHA", "EFF_REF_BASE_SHA16", "EFF_REF_INT_SHA16", "LAUNCH_CONTROL", "LAUNCH_CONTROL_SHA256",
                 "EXPECT_LAYERS", "EXPECT_HIDDEN_DIM")
EFFICACY_SCRIPT = "efficacy_check.py"


def efficacy_gate_argv(pins: dict, out_dir, gpu_host: str, ssh_key: str, server_log: str,
                       python: str = "python3") -> list:
    """Exactly the run wrapper's launch-gate (2) efficacy invocation (repo-relative paths; run with cwd = repo)."""
    return [python, EFFICACY_SCRIPT, "--direction-path", pins["EFF_DIR_GPU"],
            "--direction-path-local", pins["EFF_DIR_PATH"],
            "--expected-direction-sha256", pins["EFF_DIR_SHA256"], "--gpu-host", gpu_host, "--ssh-key", ssh_key,
            "--ids", pins["EFF_IDS"], "--out-dir", str(out_dir), "--server", f"http://localhost:{pins['SERVER_PORT']}",
            "--gen-model-name", "GLM-5.3", "--alpha", pins["EFF_ALPHA"], "--max-tokens", "256",
            "--sequence", "base,base,int",
            "--launch-control", pins["LAUNCH_CONTROL"], "--launch-control-sha256", pins["LAUNCH_CONTROL_SHA256"],
            "--expect-layers", pins["EXPECT_LAYERS"], "--expect-hidden-dim", pins["EXPECT_HIDDEN_DIM"],
            "--server-log", server_log]


def continuity(summary_path, ref_base16: str, ref_int16: str) -> tuple[bool, str]:
    """the run wrapper's continuity rule: PASS, and base_r1 / int_r1 sha16 lists == the pinned references."""
    import json
    try:
        s = json.loads(Path(summary_path).read_text())
        ph = {q["phase"]: [e["output_token_ids_sha256"][:16] for e in q["per_id"]] for q in s["phases"] if "per_id" in q}
        base, intv = ",".join(ph["base_r1"]), ",".join(ph["int_r1"])
        ok = bool(s["verdict"]["PASS"]) and base == ref_base16 and intv == ref_int16
        return ok, ("OK" if ok else f"MISMATCH base={base} int={intv} pass={s['verdict']['PASS']}")
    except (OSError, ValueError, KeyError, TypeError) as e:
        return False, f"unreadable efficacy summary {summary_path}: {type(e).__name__}: {e}"


def base_equiv_gate(pins: dict, repo, out_dir, gpu_host: str, ssh_key: str, server_log: str,
                    python: str | None = None, run=subprocess.run) -> dict:
    """Write the L form and verify the base (and intervened) outputs against the pinned efficacy reference, by sha,
    on THIS server instance, before any eval counts. ``out_dir`` must not exist (the efficacy check creates it).
    Returns the record; raises BaseEquivRefusal."""
    import sys
    repo, out_dir = Path(repo), Path(out_dir)
    bad = [k for k in EFF_GATE_PINS if pins.get(k, "") in ("", "REPIN")]
    if bad:
        raise BaseEquivRefusal(f"{REFUSED}: base-equivalence gate: not pinned {bad}")
    for fk, sk in (("EFF_IDS", "EFF_IDS_SHA256"), ("EFF_DIR_PATH", "EFF_DIR_SHA256")):
        f = repo / pins[fk]
        got = hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else "missing"
        if got != pins[sk]:
            raise BaseEquivRefusal(f"{REFUSED}: base-equivalence gate: {pins[fk]} sha {got} != {pins[sk]}")
    if out_dir.exists():
        raise BaseEquivRefusal(f"{REFUSED}: base-equivalence gate: {out_dir} exists (fresh dir per gate)")
    argv = efficacy_gate_argv(pins, out_dir, gpu_host, ssh_key, server_log, python or sys.executable)
    r = run(argv, cwd=str(repo), capture_output=True, text=True)
    rec = {"argv": argv[1:], "rc": r.returncode, "out_dir": str(out_dir),
           "ref_base_sha16": pins["EFF_REF_BASE_SHA16"], "ref_int_sha16": pins["EFF_REF_INT_SHA16"]}
    if out_dir.is_dir():
        (out_dir / "efficacy_gate.log").write_text((r.stdout or "") + (r.stderr or ""))
    if r.returncode != 0:
        raise BaseEquivRefusal(f"{REFUSED}: base-equivalence gate: efficacy check rc {r.returncode} (see {out_dir})")
    summ = out_dir / "efficacy_summary.json"
    ok, detail = continuity(summ, pins["EFF_REF_BASE_SHA16"], pins["EFF_REF_INT_SHA16"])
    rec.update(ok=ok, detail=detail,
               summary_sha256=hashlib.sha256(summ.read_bytes()).hexdigest() if summ.is_file() else None)
    if not ok:
        raise BaseEquivRefusal(f"{REFUSED}: base-equivalence gate: {detail} (baseline shift = hard stop)")
    return rec

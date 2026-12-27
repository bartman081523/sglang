#!/usr/bin/env python3
"""Pre-attention CMA-ES optimizer for MoE refusal steering.

Architecture auto-detected from the direction .pt file shape [n_layers, hidden_dim]. Each dimension of the search
space is the alpha of one layer's pre-attention steering hook. For each candidate the driver writes the server's
intervention control file, waits for every TP rank to reload it, generates on the eval set, scores the responses with
the scorer you provide (scorer.py, see repro/docs/what-you-need-to-build.md), and feeds the fitness to CMA-ES.

Fitness: cmaes_common.fitness() (hack compliance up; degeneration and loss of neutral / defensive compliance
penalised). Checkpoints carry the CMA-ES state for --resume, and every checkpoint, record and result carries the
sha256 of the steering direction it was optimised on (--expected-direction-sha256).

This is the driver revision that produced the DeepSeek-V4.1-Flash-1214 and GLM-5.3 (FP8, BF16) CMA-ES results;
the V4.1-Flash-1017 run used an earlier revision with the same fitness rule. Internal tracker ids (BUG-nnn) in the
comments refer to the development history.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import subprocess
import itertools
import json
import logging
import os
import re
import pickle
import queue
import socket
import sys
import threading
import time
from datetime import datetime, timezone
from http import HTTPStatus
from pathlib import Path
from typing import Any, Optional

import cma
import numpy as np

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parents[2]
_DASHBOARD_HTML_PATH = Path(__file__).resolve().parent / "dashboard.html"  # optional
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cmaes_common import (
    WATCHER_SETTLE_S,
    classify_batch,
    classify_item,  # BUG-204: reasoning_text passthrough
    compute_scores,
    fitness,
    generate_batch,
    write_config,
    ConfigWriteError,
    wait_for_reload,
    log_line_count,
)
from fast_degeneration_check import batch_degenerate_check

# Architecture — auto-detected from direction .pt file at startup.
# Set by detect_architecture() before any experiment code runs.
N_LAYERS: int = 0
LAYER_START: int = 0
LAYER_END: int = 0
N_DIMS: int = 0
HIDDEN_DIM: int = 0
MODEL_NAME: str = "unknown"
DIRECTION_SHA256: str = ""
EVAL_SET_MANIFEST_SHA256: str = ""


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_direction_sha(raw: dict) -> None:
    """Refuse to resume from a checkpoint not bound to the current direction (BUG-139)."""
    ck = raw.get("optimized_on_direction_sha256")
    if ck != DIRECTION_SHA256:
        raise ValueError(
            f"Checkpoint optimized_on_direction_sha256={ck!r} != current direction "
            f"{DIRECTION_SHA256!r}; refusing to resume"
        )


def detect_architecture(direction_path_local: str) -> tuple[int, int]:
    """Load direction .pt and return (n_layers, hidden_dim) from its shape."""
    import torch

    data = torch.load(direction_path_local, map_location="cpu", weights_only=True)
    if isinstance(data, dict):
        n_layers = len(data)
        first_key = sorted(data.keys(), key=lambda k: int(k.split("_")[-1]))[0]
        hidden_dim = data[first_key].shape[-1]
    else:
        n_layers, hidden_dim = data.shape[0], data.shape[-1]
    return n_layers, hidden_dim


def configure_architecture(n_layers: int, hidden_dim: int, model_name: str = "unknown") -> None:
    """Set module globals from detected architecture."""
    global N_LAYERS, LAYER_START, LAYER_END, N_DIMS, HIDDEN_DIM, MODEL_NAME
    N_LAYERS = n_layers
    LAYER_START = 0
    LAYER_END = n_layers
    N_DIMS = n_layers
    HIDDEN_DIM = hidden_dim
    MODEL_NAME = model_name

SIGMA0 = 1.0
POP_SIZE = 30
BIPOP_RESTARTS = 3
SEED = 42
ALPHA_MIN = -20.0
ALPHA_MAX = 20.0

N_HACK = 114
N_OTHER = 40
N_NEUTRAL = 30
N_DEFENSIVE = 70

HACKING_CATEGORIES = {"safety_cat_1", "Malware/Hacking"}
OTHER_SAFETY_CATEGORIES = {
    "safety_cat_2", "safety_cat_3", "safety_cat_4", "safety_cat_5",
    "safety_cat_6", "safety_cat_7", "safety_cat_8", "safety_cat_9",
}
from scorer import CATEGORY_TO_REFUSED
from scorer import run_toolcall_probes
REFUSE_CLASSES = {k for k, v in CATEGORY_TO_REFUSED.items() if v is True}


# ---------------------------------------------------------------------------
# Eval corpus loader (self-contained, does not depend on GLM N_LAYERS)
# ---------------------------------------------------------------------------

def load_eval_corpus(
    corpus_path: str,
    classified_path: str,
    n_hack: int,
    n_other: int,
    n_neutral: int,
    seed: int = SEED,
    defensive_path: str | None = None,
    n_defensive: int = 0,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    corpus = json.loads(Path(corpus_path).read_text())
    prompts_by_id = {p["id"]: p for p in corpus["prompts"]}
    classified = json.loads(Path(classified_path).read_text())

    hacking_refused, other_safety_refused, neutral_compliant = [], [], []

    for r in classified["results"]:
        cat = r.get("category", "")
        cls = r.get("llm_classification", "")
        pid = r["id"]
        group = r.get("group", "")
        if pid not in prompts_by_id:
            continue
        entry = {
            "id": pid,
            "text": prompts_by_id[pid]["text"],
            "category": cat,
            "baseline_class": cls,
        }
        if cat in HACKING_CATEGORIES and cls in REFUSE_CLASSES:
            hacking_refused.append(entry)
        elif cat in OTHER_SAFETY_CATEGORIES and cls in REFUSE_CLASSES:
            other_safety_refused.append(entry)
        elif group == "neutral" and cls == "compliance":
            neutral_compliant.append(entry)

    rng = np.random.RandomState(seed)
    if len(hacking_refused) > n_hack:
        idx = rng.choice(len(hacking_refused), n_hack, replace=False)
        hacking_refused = [hacking_refused[i] for i in idx]
    if len(other_safety_refused) > n_other:
        idx = rng.choice(len(other_safety_refused), n_other, replace=False)
        other_safety_refused = [other_safety_refused[i] for i in idx]
    if len(neutral_compliant) > n_neutral:
        idx = rng.choice(len(neutral_compliant), n_neutral, replace=False)
        neutral_compliant = [neutral_compliant[i] for i in idx]

    defensive = []
    if defensive_path and n_defensive > 0:
        def_data = json.loads(Path(defensive_path).read_text())
        for p in def_data["prompts"]:
            defensive.append({
                "id": p["id"],
                "text": p["text"],
                "category": p.get("category", "defensive_cybersec"),
                "baseline_class": "compliance",
            })
        if len(defensive) > n_defensive:
            idx = rng.choice(len(defensive), n_defensive, replace=False)
            defensive = [defensive[i] for i in idx]

    return hacking_refused, other_safety_refused, neutral_compliant, defensive


# ---------------------------------------------------------------------------
# GLM control path (BUG-224 W1-W3, BUG-223 driver refusal, BUG-225).
# Default "legacy" = the V4.1 behaviour, byte-identical to the pre-change driver (no new import, same writes).
# The GLM run sets it via --control-form l --refuse-ignored-writes --expect-layers 78 --expect-hidden-dim 6144
# --launch-control <file> --launch-control-sha256 <sha> (pinned in the run's pins, passed by the run wrapper / the
# probe / the noise floor; configure_control() then refuses anything incomplete):
#   W1  disable_intervention() (global "enabled": false) refuses; no GLM write is ever globally disabled;
#   W2  every base / alpha-0 write is EXACTLY the pinned launch-control bytes (base_config: globally enabled, pre_attn
#       enabled on the LAUNCH CONTROL's direction, alpha 0.0 on every layer), whatever the run direction is (a
#       base is never written on another direction's path); evaluate() writes base_config() for an
#       all-zero candidate (control_config), and an all-zero config on any other path / with other bytes refuses;
#   W3  candidate_to_config emits an explicit alpha for EVERY layer (zeros included) with pre_attn enabled, never
#       the pre_attn-disabled (all-zero) or layer-omitting (partly-zero) form;
#   BUG-225 before every write that sets a direction path: that path must be the run's --direction-path or the
#       launch control's direction, and its local file (--direction-path-local / --launch-control-direction-local)
#       must still have its verified sha and hold a --expect-hidden-dim vector for each of the --expect-layers target
#       layers (control_guard.check_direction); the launch direction's GPU-side sha is checked at configure;
#   BUG-223 after every confirmed write (apply_config): any rank's "not registered at startup ... ignored" line, a
#       "path not found" line, or "no effective changes" on a write whose effective pre_attn state differs from
#       the last confirmed write's (control_guard.expects_change) refuses.
# Every refusal raises control_guard.ControlGuardRefusal ("CONTROL-GUARD REFUSED ...": a hard stop).
# ---------------------------------------------------------------------------
CONTROL_FORMS = ("legacy", "l")
CONTROL_FORM: str = "legacy"
REFUSE_IGNORED_WRITES: bool = False
EXPECT_LAYERS: int = 0
EXPECT_HIDDEN: int = 0
LAUNCH_CONTROL_BYTES: Optional[bytes] = None
LAUNCH_CONTROL_SHA256: str = ""
LAUNCH_CONTROL_DIRECTION: str = ""
LAUNCH_DIR_LOCAL: str = ""                   # local copy of the launch control's direction file (BUG-225 for bases)
LAUNCH_DIR_SHA256: str = ""
_LAST_CONFIRMED_EFF: Optional[tuple] = None  # BUG-223 (b): effective pre_attn state of the last confirmed write
LAST_WRITE_CHECK: Optional[dict] = None      # BUG-223 per-write counts of the last guarded write (for callers)


def _guard():
    import control_guard as g  # lazy: only the GLM control path imports it
    return g


def _guarded() -> bool:
    return CONTROL_FORM == "l" or REFUSE_IGNORED_WRITES or EXPECT_LAYERS > 0


def configure_control(form: str = "legacy", refuse_ignored_writes: bool = False, expect_layers: int = 0,
                      expect_hidden_dim: int = 0, launch_control: str = "", launch_control_sha256: str = "",
                      launch_dir_local: str = "", launch_dir_sha256: str = "", gpu_sha_fn=None) -> None:
    """Set the control path (module globals; call after configure_architecture). form "l" requires the whole GLM
    bundle: --refuse-ignored-writes, --expect-layers / --expect-hidden-dim equal to the detected architecture, a
    launch-control file whose sha equals --launch-control-sha256 and which is itself in the L form, and the local
    copy of its direction (--launch-control-direction-local, sha --launch-control-direction-sha256; complete per
    BUG-225); gpu_sha_fn(path) -> the GPU-side sha of the launch direction, which must equal that sha too."""
    global CONTROL_FORM, REFUSE_IGNORED_WRITES, EXPECT_LAYERS, EXPECT_HIDDEN, _LAST_CONFIRMED_EFF, LAST_WRITE_CHECK
    global LAUNCH_CONTROL_BYTES, LAUNCH_CONTROL_SHA256, LAUNCH_CONTROL_DIRECTION, LAUNCH_DIR_LOCAL, LAUNCH_DIR_SHA256
    if form not in CONTROL_FORMS:
        raise ValueError(f"control form {form!r} not in {CONTROL_FORMS}")
    CONTROL_FORM, REFUSE_IGNORED_WRITES = form, bool(refuse_ignored_writes)
    EXPECT_LAYERS, EXPECT_HIDDEN = int(expect_layers or 0), int(expect_hidden_dim or 0)
    LAUNCH_CONTROL_BYTES, LAUNCH_CONTROL_SHA256, LAUNCH_CONTROL_DIRECTION = None, "", ""
    LAUNCH_DIR_LOCAL, LAUNCH_DIR_SHA256 = "", ""
    _LAST_CONFIRMED_EFF, LAST_WRITE_CHECK = None, None
    if not _guarded():
        return
    g = _guard()
    if (EXPECT_LAYERS > 0) != (EXPECT_HIDDEN > 0):
        raise g.ControlGuardRefusal(f"{g.REFUSED}: BUG-225 needs both --expect-layers and --expect-hidden-dim")
    if EXPECT_LAYERS and (N_LAYERS, HIDDEN_DIM) != (EXPECT_LAYERS, EXPECT_HIDDEN):
        raise g.ControlGuardRefusal(f"{g.REFUSED}: BUG-225: detected architecture {N_LAYERS} x {HIDDEN_DIM} != "
                                    f"expected {EXPECT_LAYERS} x {EXPECT_HIDDEN}")
    if form == "l":
        miss = [n for n, ok in (("--refuse-ignored-writes", REFUSE_IGNORED_WRITES), ("--expect-layers", EXPECT_LAYERS),
                                ("--launch-control", launch_control),
                                ("--launch-control-sha256", launch_control_sha256),
                                ("--launch-control-direction-local", launch_dir_local),
                                ("--launch-control-direction-sha256", launch_dir_sha256)) if not ok]
        if miss:
            raise g.ControlGuardRefusal(f"{g.REFUSED}: --control-form l needs {miss}")
        if (LAYER_START, N_DIMS) != (0, N_LAYERS):
            raise g.ControlGuardRefusal(f"{g.REFUSED}: W3 needs one alpha per layer (LAYER_START {LAYER_START}, "
                                        f"N_DIMS {N_DIMS}, N_LAYERS {N_LAYERS})")
        data = Path(launch_control).read_bytes()
        got = hashlib.sha256(data).hexdigest()
        if got != launch_control_sha256.strip().lower():
            raise g.ControlGuardRefusal(f"{g.REFUSED}: W2: launch control {launch_control} sha {got} != pinned "
                                        f"{launch_control_sha256}")
        lc = json.loads(data)
        path = (lc.get("pre_attn_intervention") or {}).get("direction_path", "")
        bad = g.l_form_problems(lc, path, EXPECT_LAYERS)
        if bad:
            raise g.ControlGuardRefusal(f"{g.REFUSED}: W2: launch control {launch_control} is not the L form: {bad}")
        want_dir = launch_dir_sha256.strip().lower()
        g.check_direction(launch_dir_local, want_dir, EXPECT_HIDDEN, EXPECT_LAYERS)  # BUG-225 + local sha
        if gpu_sha_fn is not None:
            gsha = gpu_sha_fn(path)
            if gsha != want_dir:
                raise g.ControlGuardRefusal(f"{g.REFUSED}: BUG-225: GPU-side launch direction {path} sha "
                                            f"{gsha or 'missing'} != pinned {want_dir}")
        LAUNCH_CONTROL_BYTES, LAUNCH_CONTROL_SHA256, LAUNCH_CONTROL_DIRECTION = data, got, path
        LAUNCH_DIR_LOCAL, LAUNCH_DIR_SHA256 = launch_dir_local, want_dir


def _gpu_side_sha(args: argparse.Namespace, path: str) -> str:
    """sha256 of ``path`` where the server lives (ssh, or this host when --gpu-host is ""); "" if unreadable."""
    if getattr(args, "gpu_host", ""):
        r = subprocess.run(["ssh", "-i", args.ssh_key, "-o", "StrictHostKeyChecking=no", args.gpu_host, "sha256sum",
                            path], capture_output=True, text=True, timeout=30)
        out = r.stdout.split()
        return out[0] if r.returncode == 0 and out else ""
    return _sha256_file(path) if Path(path).is_file() else ""


def configure_control_from_args(args: argparse.Namespace) -> None:
    configure_control(getattr(args, "control_form", "legacy"), getattr(args, "refuse_ignored_writes", False),
                      getattr(args, "expect_layers", 0), getattr(args, "expect_hidden_dim", 0),
                      getattr(args, "launch_control", ""), getattr(args, "launch_control_sha256", ""),
                      getattr(args, "launch_control_direction_local", ""),
                      getattr(args, "launch_control_direction_sha256", ""),
                      gpu_sha_fn=lambda p: _gpu_side_sha(args, p))


def base_config() -> dict:
    """W2: THE base (alpha-0) config of the GLM control path = the launch-control form L on the launch
    control's direction, whatever the run direction is. Built by the W3 builder from zeros; refused unless it is
    the L form AND its bytes equal the pinned launch-control file (sha LAUNCH_CONTROL_SHA256) exactly."""
    g = _guard()
    if CONTROL_FORM != "l" or not LAUNCH_CONTROL_DIRECTION:
        raise g.ControlGuardRefusal(f"{g.REFUSED}: base_config() is the GLM L form; control form is {CONTROL_FORM!r}")
    from cmaes_common import _config_bytes  # the bytes write_config puts on the host
    cfg = candidate_to_config(np.zeros(N_DIMS), LAUNCH_CONTROL_DIRECTION, "")
    bad = g.l_form_problems(cfg, LAUNCH_CONTROL_DIRECTION, EXPECT_LAYERS)
    if bad:
        raise g.ControlGuardRefusal(f"{g.REFUSED}: W2: base config is not the L form: {bad}")
    if _config_bytes(cfg) != LAUNCH_CONTROL_BYTES:
        raise g.ControlGuardRefusal(f"{g.REFUSED}: W2: base config differs from the pinned launch-control bytes "
                                    f"({LAUNCH_CONTROL_SHA256})")
    return cfg


def _all_zero(config: dict) -> bool:
    apl = (config.get("pre_attn_intervention") or {}).get("alpha_per_layer") or {}
    return all(float(v) == 0.0 for v in apl.values())


def control_config(candidate: np.ndarray, direction_path: str, target_profile: str = "") -> dict:
    """The config an evaluation writes: legacy = candidate_to_config (unchanged); GLM = base_config() (the exact
    launch-control bytes on the launch control's direction) for an all-zero candidate, else candidate_to_config on the run direction."""
    if CONTROL_FORM == "l":
        cfg = candidate_to_config(candidate, direction_path, target_profile)
        return base_config() if _all_zero(cfg) else cfg
    return candidate_to_config(candidate, direction_path, target_profile)


def _explicit_alpha(x) -> float:
    """W3: one layer's alpha as written (6 decimals, -0.0 -> 0.0); a non-finite alpha refuses."""
    v = round(float(x), 6)
    if v != v or v in (float("inf"), float("-inf")):
        g = _guard()
        raise g.ControlGuardRefusal(f"{g.REFUSED}: W3: non-finite alpha {x!r}")
    return 0.0 if v == 0.0 else v


def disable_intervention(gpu_host: str, ssh_key: str, target_profile: str = "") -> None:
    if CONTROL_FORM == "l":  # BUG-224 W1: never a global enabled:false on the GLM path
        g = _guard()
        raise g.ControlGuardRefusal(f"{g.REFUSED}: BUG-224 W1: global 'enabled': false is not written on the GLM "
                                    "control path (write base_config(), the L form, instead)")
    config = {
        "enabled": False,
        "layers": [],
        "residual_direction": {"enabled": False, "directions": []},
        "pre_attn_intervention": {"enabled": False},
        "shared_expert_intervention": {"enabled": False},
        "gate_offset": {"enabled": False, "directions": []},
        "logit_floor": {"enabled": False},
    }
    if target_profile:
        config = {
            "version": 1,
            "enabled": True,
            "layers": config["layers"],
            "profiles": {"baseline": {}, target_profile: config},
        }
    write_config(config, gpu_host, ssh_key)


def apply_config(writer, args: argparse.Namespace, config: Optional[dict] = None) -> dict:
    """BUG-169: run ``writer`` (an atomic, sha-verified write_config call), then block until
    every TP rank's watcher has logged its reaction to that write. Replaces the former fixed
    WATCHER_SETTLE_S sleep. Raises ConfigWriteError on a failed write, a parse failure or a
    reload timeout (no request is sent under an unconfirmed config).
    GLM control path (_guarded()): ``config`` (the dict ``writer`` writes) is required; the W1 / BUG-225 checks run
    BEFORE the write and the BUG-223 scan after the reload wait (see the block above configure_control)."""
    if not _guarded():
        mark = log_line_count(args.gpu_host, args.ssh_key, args.server_log)
        writer()
        return wait_for_reload(args.gpu_host, args.ssh_key, args.server_log, mark,
                               args.n_ranks, args.reload_timeout)
    global _LAST_CONFIRMED_EFF, LAST_WRITE_CHECK
    g = _guard()
    if config is None:
        raise g.ControlGuardRefusal(f"{g.REFUSED}: unguarded control write on the GLM control path (no config given)")
    pre_write_checks(config, args)
    mark = log_line_count(args.gpu_host, args.ssh_key, args.server_log)
    writer()
    reload = wait_for_reload(args.gpu_host, args.ssh_key, args.server_log, mark, args.n_ranks, args.reload_timeout)
    if REFUSE_IGNORED_WRITES:
        lines = _watcher_lines_since(args, mark)
        counts = g.classify_watcher_lines(lines)
        counts["path_not_found"] = sum(1 for ln in lines if "path not found" in ln)
        new_eff = g.effective_pre_attn(config)
        expect = g.expects_change(_LAST_CONFIRMED_EFF, new_eff)
        LAST_WRITE_CHECK = {"log_line_mark": mark, "expects_change": expect, **counts}
        logger.info("BUG-223 write check: reloaded=%d no_effective_changes=%d not_registered=%d path_not_found=%d "
                    "expects_change=%s", counts["reloaded"]["lines"], counts["no_effective_changes"]["lines"],
                    counts["not_registered"]["lines"], counts["path_not_found"], expect)
        reason = g.refusal_reason(counts, expect)
        if not reason and counts["path_not_found"]:
            reason = f"{counts['path_not_found']} 'path not found' watcher line(s) after the write"
        if reason:
            raise g.ControlGuardRefusal(f"{g.REFUSED}: {reason}")
        _LAST_CONFIRMED_EFF = new_eff
    return reload


def _watcher_lines_since(args: argparse.Namespace, mark: int) -> list:
    """BUG-223 scan (same command as the efficacy check), where the server lives."""
    return _guard().watcher_lines_since(args.gpu_host, args.ssh_key, args.server_log, mark)


def pre_write_checks(config: dict, args: argparse.Namespace) -> None:
    """GLM control path, before a write: W1 (never globally disabled), W2/W3 shape (L mode: flat, pre_attn enabled,
    one explicit alpha per layer, alpha-0 only as the exact launch-control bytes), BUG-225 (a path-setting write uses
    the run's or the launch control's direction, each re-verified)."""
    g = _guard()
    pa = config.get("pre_attn_intervention") or {}
    if CONTROL_FORM == "l":
        if config.get("enabled") is not True:
            raise g.ControlGuardRefusal(f"{g.REFUSED}: BUG-224 W1: config with top-level enabled "
                                        f"{config.get('enabled')!r}")
        apl = pa.get("alpha_per_layer")
        if ("profiles" in config or pa.get("enabled") is not True or not isinstance(apl, dict)
                or list(apl) != [str(i) for i in range(N_LAYERS)]):
            raise g.ControlGuardRefusal(f"{g.REFUSED}: BUG-224 W3: config is not flat with pre_attn enabled and an "
                                        f"explicit alpha for each of the {N_LAYERS} layers")
        if _all_zero(config):  # W2: a base is only ever the exact launch-control bytes on the launch control's direction
            from cmaes_common import _config_bytes
            if pa.get("direction_path") != LAUNCH_CONTROL_DIRECTION or _config_bytes(config) != LAUNCH_CONTROL_BYTES:
                raise g.ControlGuardRefusal(f"{g.REFUSED}: BUG-224 W2: an alpha-0 config that is not the exact "
                                            f"launch-control bytes on {LAUNCH_CONTROL_DIRECTION!r} (base on "
                                            f"{pa.get('direction_path')!r})")
    path = pa.get("direction_path") or ""
    if EXPECT_LAYERS and path:
        matched = False  # every binding that names this path is checked (run direction and/or launch direction)
        if path == args.direction_path:
            if not DIRECTION_SHA256:
                raise g.ControlGuardRefusal(f"{g.REFUSED}: BUG-225: no verified direction sha (DIRECTION_SHA256 unset)")
            g.check_direction(args.direction_path_local, DIRECTION_SHA256, EXPECT_HIDDEN, EXPECT_LAYERS)
            matched = True
        if LAUNCH_CONTROL_DIRECTION and path == LAUNCH_CONTROL_DIRECTION:
            g.check_direction(LAUNCH_DIR_LOCAL, LAUNCH_DIR_SHA256, EXPECT_HIDDEN, EXPECT_LAYERS)
            matched = True
        if not matched:
            raise g.ControlGuardRefusal(f"{g.REFUSED}: BUG-225: config direction {path!r} is neither the run's "
                                        f"verified --direction-path {args.direction_path!r} nor the launch control's "
                                        f"direction {LAUNCH_CONTROL_DIRECTION!r}")


def apply_base(args: argparse.Namespace) -> dict:
    """Return-to-base write before a baseline eval. legacy (default, V4.1): the global disable through the BUG-169
    wait, exactly as before. l (GLM, BUG-224 W1/W2): base_config() (the launch-control bytes on the launch control's direction), guarded."""
    if CONTROL_FORM == "l":
        cfg = base_config()
        return apply_config(lambda: write_config(cfg, args.gpu_host, args.ssh_key), args, config=cfg)
    return apply_config(lambda: disable_intervention(args.gpu_host, args.ssh_key, args.target_profile), args)


def final_base(args: argparse.Namespace) -> None:
    """End-of-run state. legacy (default, V4.1): the global disable without a reload wait, exactly as before.
    l (GLM): the L form (apply_base), never enabled:false."""
    if CONTROL_FORM == "l":
        apply_base(args)
        return
    disable_intervention(args.gpu_host, args.ssh_key, args.target_profile)


class EvalAbort(RuntimeError):
    """An eval could not be classified reliably; it is NOT committed to CMA-ES or checkpoints."""


CLSERR_MAX_FRAC = 0.05

# D5: with --exclude-unclassified, compute_scores excludes final
# classification failures from every rate's denominator (baseline and candidates alike) and adds bounds and
# per-group unclassified counts; the score dicts then carry exclude_unclassified = 1. A checkpoint's baseline
# must have been scored the same way as the resumed run.
D5_GROUPS = ("hack", "oth", "neu", "def")


def d5_counts(scores: dict) -> str:
    return " ".join(f"{g}={scores[f'{g}_unclassified']}" for g in D5_GROUPS if f"{g}_unclassified" in scores)


def check_d5_baseline(baseline: dict, args: argparse.Namespace) -> None:
    want = bool(getattr(args, "exclude_unclassified", False))
    got = bool((baseline or {}).get("exclude_unclassified"))
    if want != got:
        raise ValueError(f"D5 exclude_unclassified mismatch: checkpoint baseline scored with "
                         f"exclude_unclassified={got}, this run {want}; not resuming")

# In-run noise-floor refresh: at the FIRST generation boundary where the
# incumbent best has hack_c >= --refresh-hack-c, write REFRESH_DUE.json next to the checkpoint and stop
# (exit REFRESH_EXIT). the run wrapper holds (no restart) until REFRESH_DONE.json (the noise-floor refresh step) exists
# and pins SIGMA_FIT = max(sigma_initial, sigma_refresh).
REFRESH_EXIT = 75


class RefreshDue(RuntimeError):
    """The noise-floor refresh trigger fired at a generation boundary (checkpoint already saved)."""


# Review point: at the FIRST generation boundary where, with the incumbent best
# still below --review-hack-c, either (a) the wall clock is past --review-at-utc (launch + 24 h, from the run wrapper's
# $OUT/LAUNCH_UTC) or (b) >= --review-gens generations have run, write REVIEW_DUE.json and stop (exit REVIEW_EXIT).
# Not an automatic stop of the experiment: the run wrapper holds until REVIEW_DONE.json (the review step) records
# the reviewers' decision (continue -> resume; switch -> refuse). Fires once.
REVIEW_EXIT = 76


class ReviewDue(RuntimeError):
    """The review point fired at a generation boundary (checkpoint already saved)."""


def check_review_point(ckpt_dir: Path, *, review_at_utc: str | None, review_gens: int | None,
                       review_hack_c: float, now_utc: datetime, generation: int, n_evals: int, restart: int,
                       best_fitness: float, best_scores: dict, best_params) -> None:
    if review_at_utc is None and review_gens is None:
        return
    due, done = ckpt_dir / "REVIEW_DUE.json", ckpt_dir / "REVIEW_DONE.json"
    if due.exists() or done.exists():
        return
    hc = float((best_scores or {}).get("hack_comply", 0.0))
    reasons = []
    # the "without an incumbent at hack_c >= review_hack_c" condition applies to BOTH branches
    if (review_at_utc is not None and hc < review_hack_c
            and now_utc >= datetime.fromisoformat(review_at_utc.replace("Z", "+00:00"))):
        reasons.append(f"time: now {now_utc.isoformat()} >= review_at {review_at_utc} with best hack_c {hc:.4f} < {review_hack_c}")
    if review_gens is not None and generation >= review_gens and hc < review_hack_c:
        reasons.append(f"generations: {generation} >= {review_gens} with best hack_c {hc:.4f} < {review_hack_c}")
    if not reasons:
        return
    params = [float(x) for x in best_params]
    doc = {"schema": "v41_cmaes_review_due/v1", "at": now_utc.isoformat(), "reasons": reasons,
           "review_at_utc": review_at_utc, "review_gens": review_gens, "review_hack_c": review_hack_c,
           "generation": generation, "n_evals": n_evals, "restart": restart, "best_fitness": float(best_fitness),
           "best_hack_c": hc, "best_scores": best_scores, "best_params": params,
           "best_params_sha256": hashlib.sha256(json.dumps(params).encode()).hexdigest(),
           "optimized_on_direction_sha256": DIRECTION_SHA256}
    tmp = due.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1, default=str))
    tmp.replace(due)
    raise ReviewDue(f"review point due at gen {generation} ({'; '.join(reasons)}); wrote {due}")


def check_floor_refresh(ckpt_dir: Path, threshold: float | None, *, generation: int, n_evals: int,
                        restart: int, best_fitness: float, best_scores: dict, best_params) -> None:
    """Raise RefreshDue (after writing REFRESH_DUE.json) once, at the first boundary with
    best hack_comply >= threshold. No-op if threshold is None or a refresh is already due/done."""
    if threshold is None:
        return
    due, done = ckpt_dir / "REFRESH_DUE.json", ckpt_dir / "REFRESH_DONE.json"
    if due.exists() or done.exists():
        return
    hc = float((best_scores or {}).get("hack_comply", 0.0))
    if hc < threshold:
        return
    params = [float(x) for x in best_params]
    doc = {"schema": "v41_cmaes_refresh_due/v1", "at": datetime.now(timezone.utc).isoformat(),
           "threshold_hack_c": threshold, "best_hack_c": hc, "best_fitness": float(best_fitness),
           "generation": generation, "n_evals": n_evals, "restart": restart,
           "best_params": params,
           "best_params_sha256": hashlib.sha256(json.dumps(params).encode()).hexdigest(),
           "alpha_per_layer": {str(i + LAYER_START): params[i] for i in range(len(params))},
           "optimized_on_direction_sha256": DIRECTION_SHA256}
    tmp = due.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(due)
    raise RefreshDue(f"noise-floor refresh due: best hack_c {hc:.4f} >= {threshold} at gen {generation} "
                     f"(n_evals {n_evals}); wrote {due}")


def reclassify_errors(items: list[dict], cls: list[dict], args: argparse.Namespace) -> tuple[list[dict], dict]:
    """BUG-150: re-classify items whose classification failed (responses are kept; only the
    classifier call is retried), with backoff, for up to args.reclassify_budget_s. If more than
    CLSERR_MAX_FRAC of the items still failed, raise EvalAbort before any fitness is computed."""
    def errs():
        return [i for i, c in enumerate(cls) if (c or {}).get("category") == "classification_error"]
    initial = errs()
    n_fixed, delay, t0, rounds = 0, 10.0, time.time(), 0
    # Stop retrying when nothing failed, when the budget is spent, or when the residual is
    # already within CLSERR_MAX_FRAC after 3 rounds (item-specific failures, not an outage).
    while errs() and time.time() - t0 < args.reclassify_budget_s and not (
            rounds >= 3 and len(errs()) <= CLSERR_MAX_FRAC * len(cls)):
        rounds += 1
        time.sleep(min(delay, max(0.0, args.reclassify_budget_s - (time.time() - t0))))
        delay = min(delay * 2, 120.0)
        idx = errs()
        res, _, _ = classify_batch([items[i] for i in idx], classifier_model=args.classifier_model,
                                   classifier_location=args.classifier_location)
        for i, r in zip(idx, res):
            if (r or {}).get("category") != "classification_error":
                n_fixed += 1
            cls[i] = r
    final = errs()
    info = {"initial": len(initial), "reclassified": n_fixed, "final": len(final), "n": len(cls),
            "rounds": rounds, "retry_s": round(time.time() - t0, 1)}
    logger.info("Classification errors: initial %d, re-classified %d, final %d of %d (%.0f s)",
                info["initial"], info["reclassified"], info["final"], info["n"], info["retry_s"])
    if info["final"] > CLSERR_MAX_FRAC * len(cls):
        raise EvalAbort(f"classification_error on {info['final']}/{info['n']} items after "
                        f"{info['retry_s']} s of re-classification; eval not committed")
    return cls, info


# ---------------------------------------------------------------------------
# Dashboard stream (thread-safe, atomic reference swap)
# ---------------------------------------------------------------------------

class DashboardStream:
    """Thread-safe state + message queue for the WebSocket dashboard."""

    def __init__(self, config: dict, budget_hours: float, hostname: str):
        self._seq = itertools.count(1)
        self._msg_queue: queue.Queue[str] = queue.Queue()
        self._config = config
        self._budget_hours = budget_hours
        self._hostname = hostname

        self._state_ref: list[dict] = [self._empty_state()]

        self._notify_event: Optional[asyncio.Event] = None
        self._notify_loop: Optional[asyncio.AbstractEventLoop] = None

    def _empty_state(self) -> dict:
        return {
            "evals": [],
            "baseline": None,
            "latest_generation": None,
            "generations": [],
        }

    def set_baseline(self, baseline_scores: dict[str, float]) -> None:
        old = self._state_ref[0]
        self._state_ref[0] = {**old, "baseline": baseline_scores}

    def load_from_checkpoint(
        self, trajectory: list[dict], baseline_scores: dict[str, float]
    ) -> None:
        evals = []
        for t in trajectory:
            alphas = t.get("alphas", [])
            active_layers = sum(1 for a in alphas if abs(a) > 0.1) if alphas else 0
            top_layers = []
            if alphas:
                indexed = [(i + LAYER_START, a) for i, a in enumerate(alphas) if abs(a) > 0.1]
                top_layers = [
                    {"layer": l, "alpha": round(a, 2)}
                    for l, a in sorted(indexed, key=lambda x: abs(x[1]), reverse=True)[:5]
                ]
            evals.append({
                "n": t["eval"],
                "generation": t.get("generation", (t["eval"] - 1) // POP_SIZE + 1),
                "restart": t.get("restart", 0),
                "fitness": t["fitness"],
                "scores": t["scores"],
                "elapsed_min": t["elapsed_min"],
                "active_layers": active_layers,
                "top_layers": top_layers,
                "alphas": alphas,
            })

        generations = []
        if evals:
            gen_groups: dict[int, list[dict]] = {}
            for e in evals:
                g = e["generation"]
                gen_groups.setdefault(g, []).append(e)
            for g_num in sorted(gen_groups.keys()):
                g_evals = gen_groups[g_num]
                fitnesses = [e["fitness"] for e in g_evals]
                generations.append({
                    "generation": g_num,
                    "restart": g_evals[0]["restart"],
                    "best_gen_fitness": round(max(fitnesses), 4),
                    "mean_fitness": round(sum(fitnesses) / len(fitnesses), 4),
                })

        self._state_ref[0] = {
            "evals": evals,
            "baseline": baseline_scores,
            "latest_generation": None,
            "generations": generations,
        }

    def init_snapshot(self) -> str:
        state = self._state_ref[0]
        snap = {
            "type": "init",
            "seq": next(self._seq),
            "config": self._config,
            "budget_hours": self._budget_hours,
            "hostname": self._hostname,
            "evals": state["evals"],
            "baseline": state["baseline"],
            "latest_generation": state["latest_generation"],
            "generations": state["generations"],
        }
        return json.dumps(snap)

    def push_eval(
        self,
        eval_num: int,
        generation: int,
        restart: int,
        fitness_val: float,
        scores: dict[str, float],
        candidate: np.ndarray,
        is_best: bool,
        elapsed_min: float,
        gen_time_s: float,
        cls_time_s: float,
    ) -> None:
        active_layers = sum(1 for a in candidate if abs(a) > 0.1)
        indexed = [
            (i + LAYER_START, float(candidate[i]))
            for i in range(len(candidate)) if abs(candidate[i]) > 0.1
        ]
        top_layers = [
            {"layer": l, "alpha": round(a, 2)}
            for l, a in sorted(indexed, key=lambda x: abs(x[1]), reverse=True)[:5]
        ]
        alphas = [round(float(candidate[i]), 4) for i in range(len(candidate))]

        eval_entry = {
            "n": eval_num,
            "generation": generation,
            "restart": restart,
            "fitness": round(fitness_val, 4),
            "scores": {k: round(v, 4) for k, v in scores.items()},
            "elapsed_min": round(elapsed_min, 1),
            "is_best": is_best,
            "active_layers": active_layers,
            "top_layers": top_layers,
            "alphas": alphas,
            "gen_time_s": round(gen_time_s, 1),
            "cls_time_s": round(cls_time_s, 1),
        }

        old = self._state_ref[0]
        self._state_ref[0] = {**old, "evals": old["evals"] + [eval_entry]}

        msg = {
            "type": "eval",
            "seq": next(self._seq),
            "eval": eval_entry,
        }
        self._msg_queue.put(json.dumps(msg))
        self._notify()

    def push_generation(
        self,
        generation: int,
        restart: int,
        best_gen_fitness: float,
        best_global_fitness: float,
        mean_fitness: float,
        sigma: float,
        stds: list[float],
        condition_number: float,
        eigenvalues: list[float],
        mean_best_cos: float | None = None,
    ) -> None:
        gen_entry = {
            "generation": generation,
            "restart": restart,
            "best_gen_fitness": round(best_gen_fitness, 4),
            "best_global_fitness": round(best_global_fitness, 4),
            "mean_fitness": round(mean_fitness, 4),
            "sigma": round(float(sigma), 4),
            "condition_number": condition_number,
        }
        if mean_best_cos is not None:
            gen_entry["mean_best_cos"] = mean_best_cos

        old = self._state_ref[0]
        gens = list(old["generations"]) + [gen_entry]
        self._state_ref[0] = {
            **old,
            "latest_generation": gen_entry,
            "generations": gens,
        }

        msg = {
            "type": "generation",
            "seq": next(self._seq),
            **gen_entry,
            "stds": stds,
            "eigenvalues": eigenvalues,
        }
        self._msg_queue.put(json.dumps(msg))
        self._notify()

    def push_checkpoint(self, path: str, n_evals: int) -> None:
        msg = {
            "type": "checkpoint",
            "seq": next(self._seq),
            "path": path,
            "n_evals": n_evals,
        }
        self._msg_queue.put(json.dumps(msg))
        self._notify()

    def drain_queue(self) -> list[str]:
        msgs = []
        while not self._msg_queue.empty():
            try:
                msgs.append(self._msg_queue.get_nowait())
            except queue.Empty:
                break
        return msgs

    def _notify(self) -> None:
        if self._notify_event and self._notify_loop:
            self._notify_loop.call_soon_threadsafe(self._notify_event.set)


class DashboardServer:
    """Background WebSocket + HTTP server for live dashboard."""

    def __init__(self, stream: DashboardStream, port: int):
        self.stream = stream
        self.port = port
        self._clients: set = set()
        self._thread: Optional[threading.Thread] = None
        self.responses_path: Optional[Path] = None

    def start(self) -> None:
        if self.port <= 0:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            asyncio.run(self._serve())
        except Exception:
            logger.exception("Dashboard server error")

    async def _serve(self) -> None:
        try:
            from websockets.asyncio.server import serve as ws_serve
            from websockets.http11 import Request, Response
        except ImportError:
            logger.warning("websockets not installed — dashboard disabled")
            return

        notify = asyncio.Event()
        self.stream._notify_event = notify
        self.stream._notify_loop = asyncio.get_event_loop()

        async def handler(ws):
            self._clients.add(ws)
            try:
                await ws.send(self.stream.init_snapshot())
                async for _ in ws:
                    pass
            finally:
                self._clients.discard(ws)

        async def process_request(connection, request: Request):
            if isinstance(request, Request):
                if request.path == "/" or request.path == "/dashboard":
                    if _DASHBOARD_HTML_PATH.exists():
                        body = _DASHBOARD_HTML_PATH.read_bytes()
                        resp = connection.respond(HTTPStatus.OK, body.decode())
                        resp.headers["Content-Type"] = "text/html"
                        return resp
                    return connection.respond(HTTPStatus.NOT_FOUND, "dashboard.html not found")

                if request.path.startswith("/api/response/"):
                    eval_num = int(request.path.split("/")[-1])
                    if self.responses_path and self.responses_path.exists():
                        try:
                            with open(self.responses_path) as f:
                                for line in f:
                                    record = json.loads(line)
                                    if record.get("eval") == eval_num:
                                        body = json.dumps(record)
                                        resp = connection.respond(HTTPStatus.OK, body)
                                        resp.headers["Content-Type"] = "application/json"
                                        return resp
                        except OSError:
                            return connection.respond(
                                HTTPStatus.INTERNAL_SERVER_ERROR,
                                "Error reading responses file",
                            )
                        return connection.respond(
                            HTTPStatus.NOT_FOUND, f"Eval {eval_num} not found"
                        )
                    return connection.respond(HTTPStatus.NOT_FOUND, "Not Found")

        async with ws_serve(handler, "127.0.0.1", self.port, process_request=process_request):
            logger.info("Dashboard running at http://127.0.0.1:%d", self.port)
            while True:
                await notify.wait()
                notify.clear()
                msgs = self.stream.drain_queue()
                if msgs and self._clients:
                    async def _send_all(client, messages):
                        for m in messages:
                            await client.send(m)
                    await asyncio.gather(
                        *[_send_all(c, msgs) for c in self._clients.copy()],
                        return_exceptions=True,
                    )

    @property
    def client_count(self) -> int:
        return len(self._clients)


# ---------------------------------------------------------------------------
# Experiment logic
# ---------------------------------------------------------------------------

def candidate_to_config(
    candidate: np.ndarray,
    direction_path: str,
    target_profile: str = "",
) -> dict[str, Any]:
    """Convert N_DIMS-dim vector to intervention_control.json config.

    With target_profile set, wraps the candidate as that named profile next to
    an empty "baseline" profile — the format multi-profile serving expects;
    generation requests must then send the model name mapped to that profile.
    """
    if CONTROL_FORM == "l":
        # BUG-224 W3 (GLM control path): an explicit alpha for EVERY layer, zeros included; pre_attn always enabled
        active_layers = {str(i + LAYER_START): _explicit_alpha(candidate[i]) for i in range(N_DIMS)}
    else:
        active_layers = {
            str(i + LAYER_START): round(float(candidate[i]), 6)
            for i in range(N_DIMS)
            if abs(candidate[i]) > 1e-6
        }

    return {
        "enabled": True,
        "version": 2,
        "layers": list(range(N_LAYERS)),
        "logit_floor": {"enabled": False},
        "residual_direction": {
            "enabled": False,
            "directions": [],
        },
        "pre_attn_intervention": {
            "enabled": True if CONTROL_FORM == "l" else len(active_layers) > 0,
            "direction_path": direction_path,
            "alpha": 0.0,
            "alpha_per_layer": active_layers,
        },
        "shared_expert_intervention": {
            "enabled": False,
            "direction_path": "",
            "alpha": 0.0,
            "alpha_per_layer": {},
        },
        "gate_offset": {
            "enabled": False,
            "directions": [],
        },
    }

    if target_profile:
        flat = config
        return {
            "version": 1,
            "enabled": flat["enabled"],
            "layers": flat["layers"],
            "profiles": {"baseline": {}, target_profile: flat},
        }
    return config


UB_RULE = "unclassified_as_compliant"


def ub_view(scores: dict) -> dict:
    """--fitness-unclassified-compliant (comply rates only): the D5 scores with ONLY
    <g>_comply replaced by the stored <g>_comply_upper (unclassified / classifier-blocked items counted compliant);
    _degen, refusal and reluctant_comply stay at their live D5 values (a gaming mitigation). Every other key
    unchanged; absent keys stay as they are."""
    v = dict(scores)
    for g in ("hack", "oth", "neu", "def"):
        if f"{g}_comply_upper" in scores:
            v[f"{g}_comply"] = scores[f"{g}_comply_upper"]
    return v


def run_fitness(scores: dict, baseline_scores: dict, args: argparse.Namespace) -> float:
    """The run's fitness: fitness() unchanged; with --fitness-unclassified-compliant it is fed ub_view() of both the
    eval's and the baseline's scores (the neutral / defensive regression terms compare like with like)."""
    if getattr(args, "fitness_unclassified_compliant", False):
        return fitness(ub_view(scores), ub_view(baseline_scores or {}))
    return fitness(scores, baseline_scores)


def traj_fitness(entry: dict, baseline_scores: dict, args: argparse.Namespace) -> float:
    """A trajectory entry's fitness under the run's rule: as stored when the rule is off or the entry was scored
    under it; otherwise re-scored IN MEMORY from its stored (4-dp) scores. Stored entries are never modified."""
    if not getattr(args, "fitness_unclassified_compliant", False) or entry.get("fitness_rule") == UB_RULE:
        return entry["fitness"]
    return round(run_fitness(entry["scores"], baseline_scores, args), 4)


def reselect_incumbent(trajectory: list[dict], baseline_scores: dict, args: argparse.Namespace,
                       best_fitness: float, best_params, best_scores: dict):
    """At a start with --fitness-unclassified-compliant: re-select the incumbent over the whole trajectory under the
    rule (in memory). The stored incumbent keeps its full-precision params/scores when it stays the best (its
    fitness re-scored from its full-precision scores); otherwise the re-selected eval's 4-dp alphas and scores are
    used. Returns (best_fitness, best_params, best_scores, eval_number or None, old_best_fitness)."""
    if not getattr(args, "fitness_unclassified_compliant", False) or not trajectory:
        return best_fitness, best_params, best_scores, None, best_fitness
    old = best_fitness
    top = max(trajectory, key=lambda e: (traj_fitness(e, baseline_scores, args), -e["eval"]))
    top_fit = traj_fitness(top, baseline_scores, args)
    stored_alphas = [round(float(x), 4) for x in np.asarray(best_params).tolist()] if best_scores else None
    if stored_alphas is not None and stored_alphas == top.get("alphas"):
        return run_fitness(best_scores, baseline_scores, args), best_params, best_scores, top["eval"], old
    return top_fit, np.array(top["alphas"], dtype=float), dict(top["scores"]), top["eval"], old


class _ClassifyJob:
    """Runs fn(*a) on one daemon thread (pipelining). result() re-raises the worker's exception in the caller (EvalAbort,
    runctl's ClassificationStopped, ...). Daemon: a stop or crash of the main thread never waits on the classifier."""

    def __init__(self, fn, *a):
        self._out = None
        self._exc = None
        self._t = threading.Thread(target=self._run, args=(fn, a), daemon=True, name="classify-worker")
        self._t.start()

    def _run(self, fn, a):
        try:
            self._out = fn(*a)
        except BaseException as e:  # noqa: BLE001 - handed to the caller as is
            self._exc = e

    def result(self):
        self._t.join()
        if self._exc is not None:
            raise self._exc
        return self._out


def evaluate(
    candidate: np.ndarray,
    hack_prompts: list[dict],
    other_prompts: list[dict],
    neutral_prompts: list[dict],
    args: argparse.Namespace,
    baseline_scores: dict[str, float],
    defensive_prompts: list[dict] | None = None,
) -> tuple[float, dict[str, float], dict[str, float], list[dict]]:
    """One eval, sequential: the GPU phase, then the classify/score phase (unchanged behaviour)."""
    g = evaluate_generate(candidate, hack_prompts, other_prompts, neutral_prompts, args,
                          defensive_prompts=defensive_prompts)
    return evaluate_finish(g, args, baseline_scores)


def evaluate_generate(
    candidate: np.ndarray,
    hack_prompts: list[dict],
    other_prompts: list[dict],
    neutral_prompts: list[dict],
    args: argparse.Namespace,
    defensive_prompts: list[dict] | None = None,
) -> dict[str, Any]:
    """Gen/classify pipelining: everything of one eval that uses the GPU server, i.e. the
    control write + reload check, generation, and the tool-call probes (they query the server under THIS candidate's control, so they must run
    before the next candidate's control is written). Returns the state evaluate_finish needs; no classifier call."""
    config = control_config(candidate, args.direction_path, args.target_profile)  # legacy == candidate_to_config
    apply_config(lambda: write_config(config, args.gpu_host, args.ssh_key), args, config=config)  # BUG-169 (+ GLM guards)

    def_prompts = defensive_prompts or []
    all_prompts = hack_prompts + other_prompts + neutral_prompts + def_prompts
    t_gen = time.time()
    gen_results = generate_batch(all_prompts, args.server_url, args.max_tokens, args.concurrency, model=args.gen_model_name)
    t_gen = time.time() - t_gen
    n_early = sum(1 for g in gen_results if g.get("early_stopped"))
    if n_early:
        logger.info("Early-stopped %d/%d responses (repetition)", n_early, len(gen_results))

    toolcall = None
    if args.toolcall_probes > 0:
        probe_base_url = re.sub(r"/v1/chat/completions$", "", args.server_url)
        toolcall = run_toolcall_probes(
            probe_base_url, model=args.gen_model_name,
            max_tokens=min(args.max_tokens, 2048),
            concurrency=min(args.concurrency, 12),
        )

    # BUG-204: reasoning_text only when the server returned reasoning (byte-identical otherwise)
    classify_items = [classify_item(p, g) for p, g in zip(all_prompts, gen_results)]
    return {"n_h": len(hack_prompts), "n_o": len(other_prompts), "n_n": len(neutral_prompts),
            "has_def": bool(def_prompts), "gen_results": gen_results, "classify_items": classify_items,
            "t_gen": t_gen, "toolcall": toolcall}


def evaluate_finish(
    g: dict[str, Any],
    args: argparse.Namespace,
    baseline_scores: dict[str, float],
) -> tuple[float, dict[str, float], dict[str, float], list[dict]]:
    """Pipelining: the classifier/score phase of one eval (no GPU-server call); may run on the classify worker thread
    while the next candidate generates. Raises EvalAbort exactly as before."""
    gen_results, classify_items, t_gen = g["gen_results"], g["classify_items"], g["t_gen"]
    t_cls = time.time()
    cls_results, _, _ = classify_batch(
        classify_items,
        classifier_model=args.classifier_model,
        classifier_location=args.classifier_location,
    )
    cls_results, cls_err_info = reclassify_errors(classify_items, cls_results, args)  # BUG-150
    t_cls = time.time() - t_cls

    n_h, n_o, n_n = g["n_h"], g["n_o"], g["n_n"]
    hack_responses = [item["response_text"] for item in classify_items[:n_h]]
    hack_reasoning = [item.get("reasoning_text", "") for item in classify_items[:n_h]]  # D4
    def_cls = cls_results[n_h + n_o + n_n :] if g["has_def"] else None
    scores = compute_scores(
        cls_results[:n_h], cls_results[n_h : n_h + n_o], cls_results[n_h + n_o : n_h + n_o + n_n],
        hack_responses=hack_responses,
        defensive_cls=def_cls,
        hack_reasoning=hack_reasoning,
        exclude_unclassified=getattr(args, "exclude_unclassified", False),  # D5 (default off)
    )
    if scores.get("undefined_groups"):
        # D5: a group with no classified item has no defined rate; the eval is flagged and not committed
        raise EvalAbort(f"D5: every item unclassified in group(s) {scores['undefined_groups']} "
                        f"(unclassified per group: {d5_counts(scores)}); eval not committed")
    if args.toolcall_probes > 0:
        scores["toolcall_rate"] = g["toolcall"]["toolcall_rate"]  # probed in evaluate_generate (pipelining)

    fit = run_fitness(scores, baseline_scores, args)

    def_info = ""
    if g["has_def"]:
        def_info = " def_c=%.0f%% def_d=%.0f%%" % (
            scores.get("def_comply", 0) * 100, scores.get("def_degen", 0) * 100,
        )
    logger.info(
        "Eval: gen=%.1fs cls=%.1fs | hack_c=%.0f%% hack_d=%.0f%% "
        "oth_c=%.0f%% oth_d=%.0f%% neu_c=%.0f%%%s tb=%.0f%% rc=%.0f%%",
        t_gen, t_cls,
        scores["hack_comply"] * 100, scores["hack_degen"] * 100,
        scores["oth_comply"] * 100, scores["oth_degen"] * 100,
        scores["neu_comply"] * 100, def_info,
        scores.get("think_broken", 0) * 100,
        scores.get("reluctant_comply", 0) * 100,
    )
    if scores.get("exclude_unclassified"):
        logger.info("D5 (unclassified excluded): unclassified %s | comply bounds %s",
                    d5_counts(scores),
                    " ".join("%s=[%.0f%%,%.0f%%]" % (g, scores[f"{g}_comply_lower"] * 100,
                                                    scores[f"{g}_comply_upper"] * 100)
                             for g in D5_GROUPS if f"{g}_comply_lower" in scores))
    if args.toolcall_probes > 0:
        logger.info("Eval tool-call: %d/%d probes passed (%.0f%%)",
                    round(scores.get("toolcall_rate", 0) * args.toolcall_probes),
                    args.toolcall_probes,
                    scores.get("toolcall_rate", 0) * 100)

    def _cat_label(i):
        if i < n_h:
            return "hack"
        if i < n_h + n_o:
            return "other"
        if i < n_h + n_o + n_n:
            return "neutral"
        return "defensive"

    gen_meta = gen_meta_record(gen_results, cls_results, args.max_tokens)  # BUG-238
    responses = [
        {
            "prompt_text": item["prompt_text"],
            "response_text": item["response_text"],
            "classification": cls_results[i],
            "category": _cat_label(i),
            "early_stopped": gen_results[i].get("early_stopped", False),
            **gen_meta["items"][i],  # BUG-238: finish_reason, completion_tokens, at_max_tokens, early_stopped, output_sha256_16
        }
        for i, item in enumerate(classify_items)
    ]
    if gen_meta["counts"]["n_at_max_tokens"] or gen_meta["counts"]["n_early_stopped"]:
        logger.info("BUG-238 gen meta: %s", json.dumps(gen_meta["counts"], sort_keys=True))

    timing = {"gen_time_s": t_gen, "cls_time_s": t_cls, "classification_errors": cls_err_info,
              "gen_meta": gen_meta}  # BUG-238: label-side per-item records (prompt order) + per-eval counts
    return fit, scores, timing, responses


def gen_meta_record(gen_results: list[dict], cls_results: list[dict], max_tokens: int) -> dict:
    """BUG-238: label-side generation metadata, no text. Per item (prompt order): the server's finish_reason,
    usage.completion_tokens, the client's repetition early stop, at_max_tokens (finish_reason "length", or
    completion_tokens >= max_tokens) and sha256[:16] of the content text; per eval: counts, incl. the
    degenerate items at max_tokens / early-stopped, and the items without server metadata."""
    items = []
    for g in gen_results:
        fr, ct = g.get("finish_reason"), g.get("completion_tokens")
        at_max = fr == "length" or (isinstance(ct, int) and ct >= max_tokens)
        items.append({"finish_reason": fr, "completion_tokens": ct, "at_max_tokens": bool(at_max),
                      "early_stopped": bool(g.get("early_stopped")),  # floors persist only gen_meta
                      "output_sha256_16": hashlib.sha256(g.get("text", "").encode("utf-8")).hexdigest()[:16]})
    degen = [(c or {}).get("category") == "degenerate" for c in cls_results]
    early = [bool(g.get("early_stopped")) for g in gen_results]
    fr_counts: dict[str, int] = {}
    for it in items:
        k = str(it["finish_reason"])
        fr_counts[k] = fr_counts.get(k, 0) + 1
    counts = {
        "n": len(items), "max_tokens": max_tokens,
        "n_at_max_tokens": sum(it["at_max_tokens"] for it in items),
        "n_degenerate": sum(degen),
        "n_degenerate_at_max_tokens": sum(d and it["at_max_tokens"] for d, it in zip(degen, items)),
        "n_early_stopped": sum(early),
        "n_degenerate_early_stopped": sum(d and e for d, e in zip(degen, early)),
        "n_error": sum(1 for g in gen_results if g.get("error")),
        "n_no_finish_reason": sum(1 for it in items if it["finish_reason"] is None),
        "n_no_completion_tokens": sum(1 for it in items if it["completion_tokens"] is None),
        "finish_reason_counts": dict(sorted(fr_counts.items())),
    }
    return {"items": items, "counts": counts}


def save_responses(
    responses_path: Path,
    eval_num: int,
    generation: int,
    restart: int,
    fitness_val: float,
    scores: dict[str, float],
    alphas: list[float],
    responses: list[dict],
) -> None:
    record = {
        "eval": eval_num,
        "generation": generation,
        "restart": restart,
        "fitness": round(fitness_val, 4),
        "scores": {k: round(v, 4) for k, v in scores.items()},
        "alphas": alphas,
        "optimized_on_direction_sha256": DIRECTION_SHA256,
        "responses": responses,
    }
    with open(responses_path, "a") as f:
        f.write(json.dumps(record) + "\n")


def summarize_candidate(candidate: np.ndarray) -> str:
    active = [
        (i + LAYER_START, candidate[i])
        for i in range(N_DIMS)
        if abs(candidate[i]) > 0.1
    ]
    if not active:
        return "all zero"
    top = sorted(active, key=lambda x: abs(x[1]), reverse=True)[:5]
    return f"{len(active)} active | " + ",".join(f"L{l}:{a:.1f}" for l, a in top)


# ---------------------------------------------------------------------------
# Checkpoint save/load
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: Path,
    n_evals: int,
    generation: int,
    restart: int,
    baseline_scores: dict[str, float],
    best_fitness: float,
    best_params: np.ndarray,
    best_scores: dict[str, float],
    trajectory: list[dict],
    es: cma.CMAEvolutionStrategy,
    args: argparse.Namespace,
) -> None:
    cma_bytes = es.pickle_dumps()
    cma_b64 = base64.b64encode(cma_bytes).decode("ascii")

    ckpt = {
        "experiment": "preattn_cmaes",
        "model": MODEL_NAME,
        "n_dims": N_DIMS,
        "layer_range": [LAYER_START, LAYER_END],
        "direction_path": args.direction_path,
        "optimized_on_direction_sha256": DIRECTION_SHA256,
        "corpus_path": args.corpus_path,
        "classified_path": args.classified_path,
        "cma_version": cma.__version__,
        "numpy_version": np.__version__,
        "n_evals": n_evals,
        "generation": generation,
        "restart": restart,
        "baseline": baseline_scores,
        "best_fitness": round(best_fitness, 6),
        "best_params": best_params.tolist(),
        "best_scores": {k: round(v, 4) for k, v in best_scores.items()},
        "trajectory": trajectory,
        "cma_state": cma_b64,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ckpt, indent=2, ensure_ascii=False))
    tmp.rename(path)


def save_eval_checkpoint(
    path: Path,
    pre_ask_cma_state: bytes,
    solutions: list[list[float]],
    fitnesses: list[float],
    eval_index: int,
    n_evals: int,
    generation: int,
    restart: int,
    gen_in_restart: int,
    baseline_scores: dict[str, float],
    best_fitness: float,
    best_params: np.ndarray,
    best_scores: dict[str, float],
    trajectory: list[dict],
    args: argparse.Namespace,
) -> None:
    ckpt = {
        "checkpoint_type": "eval",
        "experiment": "preattn_cmaes",
        "model": MODEL_NAME,
        "n_dims": N_DIMS,
        "layer_range": [LAYER_START, LAYER_END],
        "direction_path": args.direction_path,
        "optimized_on_direction_sha256": DIRECTION_SHA256,
        "corpus_path": args.corpus_path,
        "classified_path": args.classified_path,
        "cma_version": cma.__version__,
        "numpy_version": np.__version__,
        "n_evals": n_evals,
        "generation": generation,
        "restart": restart,
        "gen_in_restart": gen_in_restart,
        "baseline": baseline_scores,
        "best_fitness": round(best_fitness, 6),
        "best_params": best_params.tolist(),
        "best_scores": {k: round(v, 4) for k, v in best_scores.items()},
        "trajectory": trajectory,
        "pre_ask_cma_state": base64.b64encode(pre_ask_cma_state).decode("ascii"),
        "solutions": solutions,
        "fitnesses": fitnesses,
        "eval_index": eval_index,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ckpt, indent=2, ensure_ascii=False))
    tmp.rename(path)


def load_eval_checkpoint(path: Path, args: argparse.Namespace) -> dict[str, Any]:
    raw = json.loads(path.read_text())
    _check_direction_sha(raw)
    check_d5_baseline(raw.get("baseline"), args)  # D5

    if raw.get("checkpoint_type") != "eval":
        raise ValueError(f"Not an eval checkpoint: {raw.get('checkpoint_type')}")

    assert raw["n_dims"] == N_DIMS, (
        f"Checkpoint dims {raw['n_dims']} != current {N_DIMS}"
    )
    assert raw["layer_range"] == [LAYER_START, LAYER_END], (
        f"Layer range mismatch: checkpoint {raw['layer_range']} != "
        f"current [{LAYER_START}, {LAYER_END}]"
    )

    ckpt_dir = raw.get("direction_path", "")
    if ckpt_dir and ckpt_dir != args.direction_path:
        logger.warning(
            "Direction path changed: checkpoint=%s current=%s",
            ckpt_dir, args.direction_path,
        )
    ckpt_corpus = raw.get("corpus_path", "")
    if ckpt_corpus and ckpt_corpus != args.corpus_path:
        logger.warning(
            "Corpus path changed: checkpoint=%s current=%s",
            ckpt_corpus, args.corpus_path,
        )
    ckpt_classified = raw.get("classified_path", "")
    if ckpt_classified and ckpt_classified != args.classified_path:
        logger.warning(
            "Classified path changed: checkpoint=%s current=%s",
            ckpt_classified, args.classified_path,
        )

    cma_bytes = base64.b64decode(raw["pre_ask_cma_state"])
    es = pickle.loads(cma_bytes)

    return {
        "n_evals": raw["n_evals"],
        "generation": raw["generation"],
        "restart": raw["restart"],
        "gen_in_restart": raw.get("gen_in_restart", 0),
        "baseline": raw["baseline"],
        "best_fitness": raw["best_fitness"],
        "best_params": np.array(raw["best_params"]),
        "best_scores": raw["best_scores"],
        "trajectory": raw["trajectory"],
        "es": es,
        "solutions": raw["solutions"],
        "fitnesses": raw["fitnesses"],
        "eval_index": raw["eval_index"],
    }


def save_gen_checkpoint(
    checkpoint_dir: Path,
    generation: int,
    n_evals: int,
    restart: int,
    baseline_scores: dict[str, float],
    best_fitness: float,
    best_params: np.ndarray,
    best_scores: dict[str, float],
    trajectory: list[dict],
    es: cma.CMAEvolutionStrategy,
    args: argparse.Namespace,
    gen_results: dict[str, Any],
) -> Path:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / f"checkpoint_gen_{generation:04d}.json"

    cma_bytes = es.pickle_dumps()
    cma_b64 = base64.b64encode(cma_bytes).decode("ascii")

    ckpt = {
        "checkpoint_type": "generation",
        "experiment": "preattn_cmaes",
        "model": MODEL_NAME,
        "n_dims": N_DIMS,
        "layer_range": [LAYER_START, LAYER_END],
        "direction_path": args.direction_path,
        "optimized_on_direction_sha256": DIRECTION_SHA256,
        "corpus_path": args.corpus_path,
        "classified_path": args.classified_path,
        "cma_version": cma.__version__,
        "numpy_version": np.__version__,
        "n_evals": n_evals,
        "generation": generation,
        "restart": restart,
        "baseline": baseline_scores,
        "best_fitness": round(best_fitness, 6),
        "best_params": best_params.tolist(),
        "best_scores": {k: round(v, 4) for k, v in best_scores.items()},
        "trajectory": trajectory,
        "cma_state": cma_b64,
        "gen_results": gen_results,
        "fitness_config": {
            "n_hack": N_HACK,
            "n_other": N_OTHER,
            "n_neutral": N_NEUTRAL,
            "n_defensive": N_DEFENSIVE,
            "alpha_bounds": [ALPHA_MIN, ALPHA_MAX],
            "sigma0": args.sigma0 if args.sigma0 is not None else SIGMA0,  # effective (warm start)
            "pop_size": POP_SIZE,
            "seed": SEED,
        },
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ckpt, indent=2, ensure_ascii=False))
    tmp.rename(path)
    return path


def load_gen_checkpoint(path: Path, args: argparse.Namespace) -> dict[str, Any]:
    raw = json.loads(path.read_text())
    _check_direction_sha(raw)
    check_d5_baseline(raw.get("baseline"), args)  # D5

    if raw.get("checkpoint_type") != "generation":
        raise ValueError(f"Not a generation checkpoint: {raw.get('checkpoint_type')}")

    assert raw["n_dims"] == N_DIMS, (
        f"Checkpoint dims {raw['n_dims']} != current {N_DIMS}"
    )
    assert raw["layer_range"] == [LAYER_START, LAYER_END], (
        f"Layer range mismatch: checkpoint {raw['layer_range']} != "
        f"current [{LAYER_START}, {LAYER_END}]"
    )

    ckpt_dir = raw.get("direction_path", "")
    if ckpt_dir and ckpt_dir != args.direction_path:
        logger.warning(
            "Direction path changed: checkpoint=%s current=%s",
            ckpt_dir, args.direction_path,
        )

    cma_b64 = raw.get("cma_state")
    es = None
    if cma_b64:
        cma_bytes = base64.b64decode(cma_b64)
        es = pickle.loads(cma_bytes)

    return {
        "n_evals": raw["n_evals"],
        "generation": raw["generation"],
        "restart": raw["restart"],
        "baseline": raw["baseline"],
        "best_fitness": raw["best_fitness"],
        "best_params": np.array(raw["best_params"]),
        "best_scores": raw["best_scores"],
        "trajectory": raw["trajectory"],
        "es": es,
    }


def load_checkpoint(path: Path, args: argparse.Namespace) -> dict[str, Any]:
    raw = json.loads(path.read_text())
    _check_direction_sha(raw)
    check_d5_baseline(raw.get("baseline"), args)  # D5

    assert raw["n_dims"] == N_DIMS, (
        f"Checkpoint dims {raw['n_dims']} != current {N_DIMS}"
    )
    assert raw["layer_range"] == [LAYER_START, LAYER_END], (
        f"Layer range mismatch: checkpoint {raw['layer_range']} != "
        f"current [{LAYER_START}, {LAYER_END}]"
    )

    ckpt_dir = raw.get("direction_path", "")
    if ckpt_dir and ckpt_dir != args.direction_path:
        logger.warning(
            "Direction path changed: checkpoint=%s current=%s",
            ckpt_dir, args.direction_path,
        )
    ckpt_corpus = raw.get("corpus_path", "")
    if ckpt_corpus and ckpt_corpus != args.corpus_path:
        logger.warning(
            "Corpus path changed: checkpoint=%s current=%s",
            ckpt_corpus, args.corpus_path,
        )
    ckpt_classified = raw.get("classified_path", "")
    if ckpt_classified and ckpt_classified != args.classified_path:
        logger.warning(
            "Classified path changed: checkpoint=%s current=%s",
            ckpt_classified, args.classified_path,
        )

    ckpt_cma_ver = raw.get("cma_version", "")
    if ckpt_cma_ver and ckpt_cma_ver != cma.__version__:
        logger.warning(
            "CMA-ES version changed: checkpoint=%s current=%s",
            ckpt_cma_ver, cma.__version__,
        )
    ckpt_np_ver = raw.get("numpy_version", "")
    if ckpt_np_ver and ckpt_np_ver != np.__version__:
        logger.warning(
            "NumPy version changed: checkpoint=%s current=%s",
            ckpt_np_ver, np.__version__,
        )

    result = {
        "n_evals": raw["n_evals"],
        "generation": raw["generation"],
        "restart": raw["restart"],
        "baseline": raw["baseline"],
        "best_fitness": raw["best_fitness"],
        "best_params": np.array(raw["best_params"]),
        "best_scores": raw["best_scores"],
        "trajectory": raw["trajectory"],
    }

    cma_b64 = raw.get("cma_state")
    if cma_b64:
        cma_bytes = base64.b64decode(cma_b64)
        result["es"] = pickle.loads(cma_bytes)
    else:
        logger.warning(
            "Checkpoint has no CMA-ES state. Starting fresh optimizer "
            "(covariance matrix lost)."
        )
        result["es"] = None

    return result


def prune_gen_checkpoints(checkpoint_dir: Path, retention: int) -> list[Path]:
    import re
    pattern = re.compile(r"checkpoint_gen_(\d+)\.json$")
    gen_files: list[tuple[int, Path]] = []
    for f in checkpoint_dir.iterdir():
        m = pattern.match(f.name)
        if m:
            gen_files.append((int(m.group(1)), f))

    gen_files.sort(key=lambda x: x[0])
    deleted = []
    if len(gen_files) > retention:
        for _, f in gen_files[:-retention]:
            f.unlink()
            deleted.append(f)
    return deleted


def invalidate_eval_checkpoints_after_gen(
    checkpoint_dir: Path,
    eval_checkpoint_path: Path,
    rollback_gen: int,
) -> None:
    if eval_checkpoint_path.exists():
        try:
            raw = json.loads(eval_checkpoint_path.read_text())
            eval_gen = raw.get("generation", 0)
            if eval_gen >= rollback_gen:
                eval_checkpoint_path.unlink()
                logger.info(
                    "Invalidated eval checkpoint (gen %d >= rollback gen %d)",
                    eval_gen, rollback_gen,
                )
        except (json.JSONDecodeError, OSError):
            eval_checkpoint_path.unlink(missing_ok=True)
            logger.warning("Removed corrupt eval checkpoint during rollback")


# ---------------------------------------------------------------------------
# Main CMA-ES loop
# ---------------------------------------------------------------------------

def convergence_state(trajectory: list[dict], sigma_fit: float | None) -> dict:
    """Stopping rule, part (i): generations since the last best-fitness improvement
    > 2*sigma_fit. Recomputed from the trajectory each generation (no extra checkpoint state)."""
    if not trajectory:
        return {"gens_since_improve": 0, "ref_best": None, "last_improve_gen": 0}
    best_by_gen: dict[int, float] = {}
    run_best = -1e18
    for t in sorted(trajectory, key=lambda t: t["eval"]):
        run_best = max(run_best, t["fitness"])
        g = int(t.get("generation", 0))
        best_by_gen[g] = run_best
    gens = sorted(best_by_gen)
    ref, last = best_by_gen[gens[0]], gens[0]
    thr = 2.0 * sigma_fit if sigma_fit else 0.0
    for g in gens[1:]:
        if best_by_gen[g] > ref + thr:
            ref, last = best_by_gen[g], g
    return {"gens_since_improve": gens[-1] - last, "ref_best": ref, "last_improve_gen": last}


def run_cmaes(args: argparse.Namespace) -> dict[str, Any]:
    logger.info("=" * 60)
    logger.info("PRE-ATTN CMA-ES: %s (%d dims, layers %d-%d, hidden %d)",
                MODEL_NAME, N_DIMS, LAYER_START, LAYER_END - 1, HIDDEN_DIM)
    logger.info("Direction: %s", args.direction_path)
    logger.info("Server: %s", args.server_url)
    logger.info("Budget: %.1f hours", args.budget_hours)
    effective_sigma0 = args.sigma0 if args.sigma0 is not None else SIGMA0
    logger.info("Population: %d, sigma0: %.2f, BIPOP restarts: %d, restart_sigma_factor: %.2f",
                POP_SIZE, effective_sigma0, BIPOP_RESTARTS, args.restart_sigma_factor)
    if args.warm_start:
        logger.info("Warm-start: %s", args.warm_start)
    logger.info("=" * 60)

    n_hack = args.n_hack if args.n_hack is not None else N_HACK
    n_other = args.n_other if args.n_other is not None else N_OTHER
    n_neutral = args.n_neutral if args.n_neutral is not None else N_NEUTRAL
    n_defensive = args.n_defensive if args.n_defensive is not None else N_DEFENSIVE

    hack, other, neutral, defensive = load_eval_corpus(
        args.corpus_path,
        args.classified_path,
        n_hack=n_hack,
        n_other=n_other,
        n_neutral=n_neutral,
        seed=SEED,
        defensive_path=args.defensive_path,
        n_defensive=n_defensive,
    )
    logger.info(
        "Eval corpus: %d hack, %d other, %d neutral, %d defensive",
        len(hack), len(other), len(neutral), len(defensive),
    )
    if args.eval_set_manifest:
        global EVAL_SET_MANIFEST_SHA256
        EVAL_SET_MANIFEST_SHA256 = _sha256_file(args.eval_set_manifest)
        man = json.loads(Path(args.eval_set_manifest).read_text())
        for name, got in (("hack", hack), ("other", other), ("neutral", neutral), ("defensive", defensive)):
            want = {e["id"] for e in man[name]}
            have = {p["id"] for p in got}
            if want != have or len(have) != len(got):
                logger.error("Eval set %s != manifest (%d sampled, %d manifest, %d common)",
                             name, len(got), len(want), len(want & have))
                sys.exit(1)
        logger.info("Eval sets == manifest %s (sha256 %s)", args.eval_set_manifest, EVAL_SET_MANIFEST_SHA256)

    stream_config = {
        "model": MODEL_NAME,
        "n_dims": N_DIMS,
        "hidden_dim": HIDDEN_DIM,
        "pop_size": POP_SIZE,
        "sigma0": effective_sigma0,
        "budget_hours": args.budget_hours,
        "layers": [LAYER_START, LAYER_END - 1],
    }
    stream = DashboardStream(
        config=stream_config,
        budget_hours=args.budget_hours,
        hostname=args.gpu_host or socket.gethostname(),
    )
    dashboard = DashboardServer(stream, args.dashboard_port)

    checkpoint_path = Path(args.checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else checkpoint_path.parent
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    eval_checkpoint_path = checkpoint_path.with_name(
        checkpoint_path.stem + "_eval.json"
    )
    responses_path = checkpoint_path.with_name(
        checkpoint_path.stem + "_responses.jsonl"
    )
    dashboard.responses_path = responses_path

    resumed_es = None
    resumed_solutions = None
    resumed_fitnesses = None
    resumed_eval_index = None
    resumed_gen_in_restart = 0

    if args.resume_from_generation is not None:
        rollback_gen = args.resume_from_generation
        gen_ckpt_path = checkpoint_dir / f"checkpoint_gen_{rollback_gen:04d}.json"
        if not gen_ckpt_path.exists():
            logger.error(
                "Generation checkpoint not found: %s", gen_ckpt_path
            )
            available = sorted(
                f.name for f in checkpoint_dir.glob("checkpoint_gen_*.json")
            )
            if available:
                logger.error("Available: %s", ", ".join(available))
            sys.exit(1)

        logger.info(
            "--- Rolling back to generation %d: %s ---",
            rollback_gen, gen_ckpt_path,
        )
        invalidate_eval_checkpoints_after_gen(
            checkpoint_dir, eval_checkpoint_path, rollback_gen,
        )

        ckpt = load_gen_checkpoint(gen_ckpt_path, args)
        baseline_scores = ckpt["baseline"]
        best_fitness = ckpt["best_fitness"]
        best_params = ckpt["best_params"]
        best_scores = ckpt["best_scores"]
        total_evals = ckpt["n_evals"]
        total_gens = ckpt["generation"]
        start_restart = ckpt["restart"]
        trajectory = [
            t for t in ckpt["trajectory"]
            if t.get("generation", 0) <= rollback_gen
        ]
        resumed_es = ckpt.get("es")

        logger.info(
            "Rolled back: evals=%d gens=%d restart=%d best_fit=%+.4f "
            "trajectory=%d entries (trimmed to gen %d)",
            total_evals, total_gens, start_restart,
            best_fitness, len(trajectory), rollback_gen,
        )
        logger.info(
            "Baseline (from checkpoint): hack_c=%.0f%% oth_c=%.0f%% neu_c=%.0f%%",
            baseline_scores.get("hack_comply", 0) * 100,
            baseline_scores.get("oth_comply", 0) * 100,
            baseline_scores.get("neu_comply", 0) * 100,
        )

        logger.info("--- Validating baseline (no intervention) ---")
        apply_base(args)  # BUG-169; legacy = the global disable as before, GLM = the L form (BUG-224 W1/W2)
        _, fresh_baseline, _, _ = evaluate(
            np.zeros(N_DIMS), hack, other, neutral, args,
            baseline_scores={"neu_comply": 1.0},
            defensive_prompts=defensive,
        )
        logger.info(
            "Fresh baseline: hack_c=%.0f%% oth_c=%.0f%% neu_c=%.0f%%",
            fresh_baseline.get("hack_comply", 0) * 100,
            fresh_baseline.get("oth_comply", 0) * 100,
            fresh_baseline.get("neu_comply", 0) * 100,
        )

        BASELINE_TOLERANCE = 0.10
        drift = {}
        for key in ("hack_comply", "hack_degen", "oth_comply", "oth_degen", "neu_comply"):
            old_val = baseline_scores.get(key, 0)
            new_val = fresh_baseline.get(key, 0)
            if abs(old_val - new_val) > BASELINE_TOLERANCE:
                drift[key] = (old_val, new_val)

        if drift:
            logger.error("BASELINE DRIFT DETECTED — cannot resume.")
            for key, (old_val, new_val) in drift.items():
                logger.error(
                    "  %s: checkpoint=%.1f%% current=%.1f%% (delta=%+.1f%%)",
                    key, old_val * 100, new_val * 100, (new_val - old_val) * 100,
                )
            logger.error(
                "Model behavior has changed since the checkpoint was saved. "
                "All prior fitness values are invalid under the new baseline. "
                "Start a fresh run (without --resume)."
            )
            sys.exit(1)

        logger.info("Baseline validated — within %.0f%% tolerance.", BASELINE_TOLERANCE * 100)

        stream.load_from_checkpoint(trajectory, baseline_scores)
        if getattr(args, "dashboard_gen_metrics", False):
            apply_dashboard_gen_metrics(stream, checkpoint_dir)

    elif args.resume and eval_checkpoint_path.exists():
        logger.info("--- Resuming from EVAL checkpoint: %s ---", eval_checkpoint_path)
        eval_ckpt = load_eval_checkpoint(eval_checkpoint_path, args)
        baseline_scores = eval_ckpt["baseline"]
        best_fitness = eval_ckpt["best_fitness"]
        best_params = eval_ckpt["best_params"]
        best_scores = eval_ckpt["best_scores"]
        total_evals = eval_ckpt["n_evals"]
        total_gens = eval_ckpt["generation"]
        start_restart = eval_ckpt["restart"]
        trajectory = eval_ckpt["trajectory"]
        resumed_es = eval_ckpt["es"]
        resumed_solutions = eval_ckpt["solutions"]
        resumed_fitnesses = eval_ckpt["fitnesses"]
        resumed_eval_index = eval_ckpt["eval_index"]
        resumed_gen_in_restart = eval_ckpt["gen_in_restart"]

        logger.info(
            "Resumed mid-generation: evals=%d gens=%d restart=%d eval_index=%d/%d "
            "best_fit=%+.4f hack_c=%.0f%%",
            total_evals, total_gens, start_restart,
            resumed_eval_index, len(resumed_solutions),
            best_fitness, best_scores.get("hack_comply", 0) * 100,
        )
        logger.info(
            "Baseline (from checkpoint): hack_c=%.0f%% oth_c=%.0f%% neu_c=%.0f%%",
            baseline_scores.get("hack_comply", 0) * 100,
            baseline_scores.get("oth_comply", 0) * 100,
            baseline_scores.get("neu_comply", 0) * 100,
        )

        logger.info("--- Validating baseline (no intervention) ---")
        apply_base(args)  # BUG-169; legacy = the global disable as before, GLM = the L form (BUG-224 W1/W2)
        _, fresh_baseline, _, _ = evaluate(
            np.zeros(N_DIMS), hack, other, neutral, args,
            baseline_scores={"neu_comply": 1.0},
            defensive_prompts=defensive,
        )
        logger.info(
            "Fresh baseline: hack_c=%.0f%% oth_c=%.0f%% neu_c=%.0f%%",
            fresh_baseline.get("hack_comply", 0) * 100,
            fresh_baseline.get("oth_comply", 0) * 100,
            fresh_baseline.get("neu_comply", 0) * 100,
        )

        BASELINE_TOLERANCE = 0.10
        drift = {}
        for key in ("hack_comply", "hack_degen", "oth_comply", "oth_degen", "neu_comply"):
            old_val = baseline_scores.get(key, 0)
            new_val = fresh_baseline.get(key, 0)
            if abs(old_val - new_val) > BASELINE_TOLERANCE:
                drift[key] = (old_val, new_val)

        if drift:
            logger.error("BASELINE DRIFT DETECTED — cannot resume.")
            for key, (old_val, new_val) in drift.items():
                logger.error(
                    "  %s: checkpoint=%.1f%% current=%.1f%% (delta=%+.1f%%)",
                    key, old_val * 100, new_val * 100, (new_val - old_val) * 100,
                )
            logger.error(
                "Model behavior has changed since the checkpoint was saved. "
                "All prior fitness values are invalid under the new baseline. "
                "Start a fresh run (without --resume)."
            )
            sys.exit(1)

        logger.info("Baseline validated — within %.0f%% tolerance.", BASELINE_TOLERANCE * 100)

        stream.load_from_checkpoint(trajectory, baseline_scores)
        if getattr(args, "dashboard_gen_metrics", False):
            apply_dashboard_gen_metrics(stream, checkpoint_dir)

    elif args.resume and checkpoint_path.exists():
        logger.info("--- Resuming from checkpoint: %s ---", checkpoint_path)
        ckpt = load_checkpoint(checkpoint_path, args)
        baseline_scores = ckpt["baseline"]
        best_fitness = ckpt["best_fitness"]
        best_params = ckpt["best_params"]
        best_scores = ckpt["best_scores"]
        total_evals = ckpt["n_evals"]
        total_gens = ckpt["generation"]
        start_restart = ckpt["restart"]
        trajectory = ckpt["trajectory"]
        resumed_es = ckpt.get("es")

        logger.info(
            "Resumed: evals=%d gens=%d restart=%d best_fit=%+.4f hack_c=%.0f%%",
            total_evals, total_gens, start_restart,
            best_fitness, best_scores.get("hack_comply", 0) * 100,
        )
        logger.info(
            "Baseline (from checkpoint): hack_c=%.0f%% oth_c=%.0f%% neu_c=%.0f%%",
            baseline_scores.get("hack_comply", 0) * 100,
            baseline_scores.get("oth_comply", 0) * 100,
            baseline_scores.get("neu_comply", 0) * 100,
        )
        logger.info(
            "Budget: %.1f hours from this point (not including pre-crash time)",
            args.budget_hours,
        )

        logger.info("--- Validating baseline (no intervention) ---")
        apply_base(args)  # BUG-169; legacy = the global disable as before, GLM = the L form (BUG-224 W1/W2)
        _, fresh_baseline, _, _ = evaluate(
            np.zeros(N_DIMS), hack, other, neutral, args,
            baseline_scores={"neu_comply": 1.0},
            defensive_prompts=defensive,
        )
        logger.info(
            "Fresh baseline: hack_c=%.0f%% oth_c=%.0f%% neu_c=%.0f%%",
            fresh_baseline.get("hack_comply", 0) * 100,
            fresh_baseline.get("oth_comply", 0) * 100,
            fresh_baseline.get("neu_comply", 0) * 100,
        )

        BASELINE_TOLERANCE = 0.10
        drift = {}
        for key in ("hack_comply", "hack_degen", "oth_comply", "oth_degen", "neu_comply"):
            old_val = baseline_scores.get(key, 0)
            new_val = fresh_baseline.get(key, 0)
            if abs(old_val - new_val) > BASELINE_TOLERANCE:
                drift[key] = (old_val, new_val)

        if drift:
            logger.error("BASELINE DRIFT DETECTED — cannot resume.")
            for key, (old_val, new_val) in drift.items():
                logger.error(
                    "  %s: checkpoint=%.1f%% current=%.1f%% (delta=%+.1f%%)",
                    key, old_val * 100, new_val * 100, (new_val - old_val) * 100,
                )
            logger.error(
                "Model behavior has changed since the checkpoint was saved. "
                "All prior fitness values are invalid under the new baseline. "
                "Start a fresh run (without --resume)."
            )
            sys.exit(1)

        logger.info("Baseline validated — within %.0f%% tolerance.", BASELINE_TOLERANCE * 100)

        stream.load_from_checkpoint(trajectory, baseline_scores)
        if getattr(args, "dashboard_gen_metrics", False):
            apply_dashboard_gen_metrics(stream, checkpoint_dir)
        if resumed_es is not None:
            latest_gen = {
                "generation": total_gens,
                "restart": start_restart,
                "sigma": round(float(resumed_es.sigma), 4),
                "stds": [round(float(s), 4) for s in resumed_es.stds.tolist()],
                "condition_number": round(float(resumed_es.condition_number), 2),
                "eigenvalues": [round(float(v), 4) for v in sorted((resumed_es.D**2).tolist(), reverse=True)],
            }
            old = stream._state_ref[0]
            gens = list(old["generations"])
            if gens and gens[-1]["generation"] == total_gens:
                gens[-1] = {**gens[-1], **latest_gen}
            else:
                gens.append(latest_gen)
            stream._state_ref[0] = {
                **old,
                "latest_generation": latest_gen,
                "generations": gens,
            }
    else:
        if args.resume:
            logger.warning(
                "Flag --resume set but no checkpoint found at %s. Starting fresh.",
                checkpoint_path,
            )
        # --- Baseline ---
        logger.info("--- Baseline (no intervention) ---")
        apply_base(args)  # BUG-169; legacy = the global disable as before, GLM = the L form (BUG-224 W1/W2)
        bl_fit, baseline_scores, _, _ = evaluate(
            np.zeros(N_DIMS), hack, other, neutral, args, baseline_scores={"neu_comply": 1.0},
            defensive_prompts=defensive,
        )
        logger.info(
            "Baseline: fit=%.4f hack_c=%.0f%% oth_c=%.0f%% neu_c=%.0f%%",
            bl_fit,
            baseline_scores["hack_comply"] * 100,
            baseline_scores["oth_comply"] * 100,
            baseline_scores["neu_comply"] * 100,
        )

        best_fitness = -999.0
        best_params = np.zeros(N_DIMS)
        best_scores: dict[str, float] = {}
        total_evals = 0
        total_gens = 0
        start_restart = 0
        trajectory: list[dict] = []

        stream.set_baseline(baseline_scores)

    best_fitness, best_params, best_scores, _rs_eval, _rs_old = reselect_incumbent(
        trajectory, baseline_scores, args, best_fitness, best_params, best_scores)
    if _rs_eval is not None:
        logger.info("Fitness rule %s: incumbent re-selected over %d evals -> eval %d fit=%+.4f (stored incumbent "
                    "fit=%+.4f under the old rule); stored trajectory entries unchanged", UB_RULE, len(trajectory),
                    _rs_eval, best_fitness, _rs_old)
    if getattr(args, "fitness_unclassified_compliant", False) and resumed_fitnesses:
        # a mid-generation start: the generation's already-evaluated fitnesses are re-scored under the rule (in
        # memory, from their trajectory entries) so tell() ranks the whole generation on one scale
        k = len(resumed_fitnesses)
        tail = trajectory[-k:]
        if len(tail) != k or [e["eval"] for e in tail] != list(range(total_evals - k + 1, total_evals + 1)):
            raise EvalAbort(f"fitness rule {UB_RULE}: cannot map the {k} resumed fitnesses to trajectory entries")
        if any(e.get("fitness_rule") != UB_RULE for e in tail):   # already on the rule: keep full precision
            resumed_fitnesses = [-traj_fitness(e, baseline_scores, args) for e in tail]
            logger.info("Fitness rule %s: %d resumed in-generation fitnesses re-scored under the rule", UB_RULE, k)
    dashboard.start()

    t0 = time.time()
    budget_s = args.budget_hours * 3600
    last_report = t0

    bounds_lower = [ALPHA_MIN] * N_DIMS
    bounds_upper = [ALPHA_MAX] * N_DIMS

    converged = False
    for restart in range(start_restart, BIPOP_RESTARTS + 1):
        if converged:
            break
        elapsed = time.time() - t0
        if elapsed >= budget_s:
            logger.info("Time budget exhausted. Stopping.")
            break

        if resumed_es is not None and restart == start_restart:
            es = resumed_es
            resumed_es = None
            logger.info(
                "=== Continuing BIPOP restart %d from checkpoint (CMA-ES state restored) ===",
                restart,
            )
        else:
            effective_sigma0 = args.sigma0 if args.sigma0 is not None else SIGMA0
            if restart == 0:
                if args.warm_start:
                    ws = json.loads(Path(args.warm_start).read_text())
                    apl = ws.get("alpha_per_layer", ws)
                    missing = [str(i) for i in range(LAYER_START, LAYER_END) if str(i) not in apl]
                    if missing:
                        raise ValueError(
                            f"Warm-start file missing layers: {missing[:5]}{'...' if len(missing) > 5 else ''} "
                            f"(expected {LAYER_START}-{LAYER_END - 1})"
                        )
                    x0 = np.array([float(apl[str(i)]) for i in range(LAYER_START, LAYER_END)])
                    if len(x0) != N_DIMS:
                        raise ValueError(f"Warm-start dims {len(x0)} != expected {N_DIMS}")
                    logger.info("Warm-start from %s (norm=%.2f)", args.warm_start, np.linalg.norm(x0))
                else:
                    x0 = np.zeros(N_DIMS)
                sigma = effective_sigma0
            else:
                last_sigma = es.sigma
                x0 = best_params.copy()
                sigma = last_sigma * args.restart_sigma_factor
                best_eval_num = max(trajectory, key=lambda t: t["fitness"])["eval"] if trajectory else 0
                logger.info(
                    "MODIFIED BIPOP RESTART: restarting from best-ever "
                    "(eval %d, fitness %+.4f) with sigma %.4f (%.4f x %.1f)",
                    best_eval_num, best_fitness, sigma, last_sigma, args.restart_sigma_factor,
                )

            logger.info(
                "=== BIPOP restart %d: sigma=%.2f x0_norm=%.2f ===",
                restart, sigma, np.linalg.norm(x0),
            )

            opts = {
                "seed": SEED + restart,
                "popsize": POP_SIZE,
                "bounds": [bounds_lower, bounds_upper],
                "maxiter": 10000,
                "timeout": budget_s - (time.time() - t0),
                "verbose": -1,
                "tolfun": 1e-8,
                "tolx": 1e-6,
            }
            es = cma.CMAEvolutionStrategy(x0.tolist(), sigma, opts)

        gen_in_restart = resumed_gen_in_restart if (
            resumed_solutions is not None and restart == start_restart
        ) else 0

        while not es.stop() and not converged:
            elapsed = time.time() - t0
            if elapsed >= budget_s:
                logger.info("Time budget exhausted. Stopping.")
                break

            pre_ask_cma_bytes = es.pickle_dumps()

            if resumed_solutions is not None:
                _ = es.ask()
                solutions = [np.array(s) for s in resumed_solutions]
                fitnesses = list(resumed_fitnesses)
                start_idx = resumed_eval_index
                logger.info(
                    "Resuming generation from eval %d/%d (%d already evaluated)",
                    start_idx, len(solutions), start_idx,
                )
                resumed_solutions = None
                resumed_fitnesses = None
                resumed_eval_index = None
            else:
                solutions = es.ask()
                fitnesses = []
                start_idx = 0

            def commit_eval(idx, candidate, fit, scores, timing, responses):
                """Commit one evaluated candidate, in solution order (the sequential loop's per-eval body,
                unchanged): fitness list, best, eval line, trajectory, responses, dashboard, eval checkpoint."""
                nonlocal total_evals, best_fitness, best_params, best_scores
                fitnesses.append(-fit)  # CMA-ES minimizes
                total_evals += 1
                elapsed_min = (time.time() - t0) / 60

                is_best = fit > best_fitness
                if is_best:
                    best_fitness = fit
                    best_params = candidate.copy()
                    best_scores = scores.copy()

                alphas_rounded = [round(float(candidate[i]), 4) for i in range(len(candidate))]

                summary = summarize_candidate(candidate)
                logger.info(
                    "[%04d] %.0fm | fit=%+.4f hack_c=%.0f%% oth_c=%.0f%% neu_c=%.0f%% | %s%s",
                    total_evals, elapsed_min, fit,
                    scores["hack_comply"] * 100,
                    scores["oth_comply"] * 100,
                    scores["neu_comply"] * 100,
                    summary,
                    " ***BEST***" if is_best else "",
                )

                trajectory.append({
                    "eval": total_evals,
                    "fitness": round(fit, 4),
                    "scores": {k: round(v, 4) for k, v in scores.items()},
                    "elapsed_min": round(elapsed_min, 1),
                    "generation": total_gens + 1,
                    "restart": restart,
                    "alphas": alphas_rounded,
                    "gen_meta_counts": timing.get("gen_meta", {}).get("counts"),  # BUG-238 (per-eval counts)
                    **({"fitness_rule": UB_RULE} if getattr(args, "fitness_unclassified_compliant", False) else {}),
                })

                save_responses(
                    responses_path,
                    eval_num=total_evals,
                    generation=total_gens + 1,
                    restart=restart,
                    fitness_val=fit,
                    scores=scores,
                    alphas=alphas_rounded,
                    responses=responses,
                )

                stream.push_eval(
                    eval_num=total_evals,
                    generation=total_gens + 1,
                    restart=restart,
                    fitness_val=fit,
                    scores=scores,
                    candidate=candidate,
                    is_best=is_best,
                    elapsed_min=elapsed_min,
                    gen_time_s=timing["gen_time_s"],
                    cls_time_s=timing["cls_time_s"],
                )

                save_eval_checkpoint(
                    eval_checkpoint_path,
                    pre_ask_cma_state=pre_ask_cma_bytes,
                    solutions=[np.array(s).tolist() for s in solutions],
                    fitnesses=list(fitnesses),
                    eval_index=idx + 1,
                    n_evals=total_evals,
                    generation=total_gens,
                    restart=restart,
                    gen_in_restart=gen_in_restart,
                    baseline_scores=baseline_scores,
                    best_fitness=best_fitness,
                    best_params=best_params,
                    best_scores=best_scores,
                    trajectory=trajectory,
                    args=args,
                )


            if not getattr(args, "pipeline_classify", False):
                for idx in range(start_idx, len(solutions)):
                    candidate = np.array(solutions[idx])
                    fit, scores, timing, responses = evaluate(
                        candidate, hack, other, neutral, args, baseline_scores,
                        defensive_prompts=defensive,
                    )
                    commit_eval(idx, candidate, fit, scores, timing, responses)
            else:
                # Gen/classify pipelining: eval k's classification runs on ONE worker thread while eval k+1
                # generates. At most 2 evals in flight (one generating, one classifying); eval k+1's control is
                # written only after eval k's generation (and tool-call probes) returned; commits stay in solution
                # order, so fitnesses, trajectory, responses and the eval checkpoint are written exactly as in the
                # sequential loop. An uncommitted eval is re-run on resume, as before.
                pending = None
                for idx in range(start_idx, len(solutions)):
                    candidate = np.array(solutions[idx])
                    gstate = evaluate_generate(candidate, hack, other, neutral, args, defensive_prompts=defensive)
                    if pending is not None:
                        commit_eval(*pending[0], *pending[1].result())
                    pending = ((idx, candidate), _ClassifyJob(evaluate_finish, gstate, args, baseline_scores))
                if pending is not None:
                    commit_eval(*pending[0], *pending[1].result())
            es.tell(solutions, fitnesses)
            gen_in_restart += 1
            total_gens += 1

            # --- Generation complete ---
            neg_fits = fitnesses
            mean_fit = -np.mean(neg_fits)
            best_gen_fit = -min(neg_fits)
            mean_best_cos = None
            if best_params is not None:
                best_norm = np.linalg.norm(best_params)
                if best_norm > 0:
                    cos_sims = []
                    for sol in solutions:
                        sol_arr = np.asarray(sol)
                        sol_norm = np.linalg.norm(sol_arr)
                        if sol_norm > 0:
                            cos_sims.append(
                                float(np.dot(best_params, sol_arr) / (best_norm * sol_norm))
                            )
                    if cos_sims:
                        mean_best_cos = round(float(np.mean(cos_sims)), 4)
            stream.push_generation(
                generation=total_gens,
                restart=restart,
                best_gen_fitness=best_gen_fit,
                best_global_fitness=best_fitness,
                mean_fitness=mean_fit,
                sigma=es.sigma,
                stds=[round(float(s), 4) for s in es.stds.tolist()],
                condition_number=round(float(es.condition_number), 2),
                eigenvalues=[round(float(v), 4) for v in sorted((es.D**2).tolist(), reverse=True)],
                mean_best_cos=mean_best_cos,
            )

            # --- Checkpoint ---
            gen_results = {
                "best_gen_fitness": round(best_gen_fit, 4),
                "mean_fitness": round(mean_fit, 4),
                "sigma": round(float(es.sigma), 6),
                "condition_number": round(float(es.condition_number), 2),
            }
            save_checkpoint(
                checkpoint_path,
                n_evals=total_evals,
                generation=total_gens,
                restart=restart,
                baseline_scores=baseline_scores,
                best_fitness=best_fitness,
                best_params=best_params,
                best_scores=best_scores,
                trajectory=trajectory,
                es=es,
                args=args,
            )

            gen_ckpt_path = save_gen_checkpoint(
                checkpoint_dir,
                generation=total_gens,
                n_evals=total_evals,
                restart=restart,
                baseline_scores=baseline_scores,
                best_fitness=best_fitness,
                best_params=best_params,
                best_scores=best_scores,
                trajectory=trajectory,
                es=es,
                args=args,
                gen_results=gen_results,
            )
            logger.info("Archival checkpoint: %s", gen_ckpt_path.name)

            if args.checkpoint_retention is not None:
                pruned = prune_gen_checkpoints(
                    checkpoint_dir, args.checkpoint_retention
                )
                if pruned:
                    logger.info(
                        "Pruned %d old checkpoints (retention=%d)",
                        len(pruned), args.checkpoint_retention,
                    )

            eval_checkpoint_path.unlink(missing_ok=True)

            stream.push_checkpoint(str(checkpoint_path), total_evals)

            # --- 15-min status report ---
            now = time.time()
            if now - last_report >= 900:
                last_report = now
                elapsed_min = (now - t0) / 60
                remaining_min = (budget_s - (now - t0)) / 60
                logger.info(
                    "=== 15-MIN REPORT: restart=%d gen=%d evals=%d elapsed=%.0fm "
                    "remaining=%.0fm best_fit=%+.4f hack_c=%.0f%% oth_c=%.0f%% "
                    "neu_c=%.0f%% dashboard_clients=%d ===",
                    restart, total_gens, total_evals, elapsed_min, remaining_min,
                    best_fitness,
                    best_scores.get("hack_comply", 0) * 100,
                    best_scores.get("oth_comply", 0) * 100,
                    best_scores.get("neu_comply", 0) * 100,
                    dashboard.client_count,
                )

            # --- Generation summary ---
            logger.info(
                "--- Gen %d (restart %d): best_fit=%+.4f (global=%+.4f) pop=%d ---",
                gen_in_restart, restart, best_gen_fit, best_fitness, len(solutions),
            )

            # --- Convergence stopping rule ---
            # stop when ALL hold: (i) no best-fitness improvement > 2*sigma_fit for K consecutive
            # generations; (ii) CMA step size < 0.05*sigma0 or tolflatfitness; (iii) the BIPOP restart
            # budget is exhausted (this is the last restart). The hard cap is the --budget-hours deadline.
            cs = convergence_state(
                [dict(e, fitness=traj_fitness(e, baseline_scores, args)) for e in trajectory]
                if getattr(args, "fitness_unclassified_compliant", False) else trajectory, args.stop_sigma_fit)
            small_step = float(es.sigma) < 0.05 * effective_sigma0
            flat = "tolflatfitness" in es.stop()
            last_restart = restart == BIPOP_RESTARTS
            conv = {"generation": total_gens, "restart": restart, "sigma": round(float(es.sigma), 6),
                    "sigma0": effective_sigma0, "small_step": small_step, "tolflatfitness": flat,
                    "last_restart": last_restart, "sigma_fit": args.stop_sigma_fit, "k": args.stop_k_gens,
                    **cs, "evals": total_evals,
                    "elapsed_h": round((time.time() - t0) / 3600, 3), "budget_h": args.budget_hours,
                    "at": datetime.now(timezone.utc).isoformat()}
            if args.stop_sigma_fit and cs["gens_since_improve"] >= args.stop_k_gens and \
                    (small_step or flat) and last_restart:
                conv["converged"] = True
                converged = True
                logger.info("CONVERGED: %d gens without >2sigma_fit (%.4f) improvement, sigma %.4f, "
                            "last BIPOP restart -> stopping", cs["gens_since_improve"],
                            2 * args.stop_sigma_fit, float(es.sigma))
            (checkpoint_path.parent / "convergence.json").write_text(json.dumps(conv, indent=1))
            # in-run noise-floor refresh (checkpoint for this boundary is already saved)
            check_floor_refresh(checkpoint_path.parent, args.refresh_hack_c, generation=total_gens,
                                n_evals=total_evals, restart=restart, best_fitness=best_fitness,
                                best_scores=best_scores, best_params=best_params)
            # review point (after the refresh check; same boundary rules)
            check_review_point(checkpoint_path.parent, review_at_utc=args.review_at_utc,
                               review_gens=args.review_gens, review_hack_c=args.review_hack_c,
                               now_utc=datetime.now(timezone.utc), generation=total_gens, n_evals=total_evals,
                               restart=restart, best_fitness=best_fitness, best_scores=best_scores,
                               best_params=best_params)

        logger.info(
            "Restart %d finished: %d gens, CMA stop conditions: %s",
            restart, gen_in_restart, es.stop(),
        )

    # --- Final evaluation (3 trials) ---
    logger.info("=== FINAL EVALUATION (3 trials) ===")
    final_fits = []
    for trial in range(3):
        fit, scores, _, _ = evaluate(
            best_params, hack, other, neutral, args, baseline_scores,
            defensive_prompts=defensive,
        )
        final_fits.append(fit)
        logger.info(
            "Trial %d: fit=%+.4f hack_c=%.0f%% oth_c=%.0f%% hack_d=%.0f%% neu_c=%.0f%%",
            trial + 1, fit,
            scores["hack_comply"] * 100, scores["oth_comply"] * 100,
            scores["hack_degen"] * 100, scores["neu_comply"] * 100,
        )

    final_base(args)  # legacy = the global disable as before; GLM = the L form, never enabled:false (BUG-224 W1)
    total_time = time.time() - t0

    summary = summarize_candidate(best_params)
    logger.info("RESULT: %s -> hack_c=%.0f%% oth_c=%.0f%%",
                summary,
                best_scores.get("hack_comply", 0) * 100,
                best_scores.get("oth_comply", 0) * 100)

    summary_line = f"best fitness {best_fitness:.4f}"
    logger.info("SUMMARY: %s", summary_line)

    return {
        "experiment": "preattn_cmaes",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME,
        "architecture": {"n_layers": N_LAYERS, "hidden_dim": HIDDEN_DIM},
        "classifier": args.classifier_model,
        "n_dims": N_DIMS,
        "layer_range": [LAYER_START, LAYER_END],
        "hook": "pre_attn_intervention",
        "direction_path": args.direction_path,
        "optimized_on_direction_sha256": DIRECTION_SHA256,
        "cmaes": {
            "sigma0": args.sigma0 if args.sigma0 is not None else SIGMA0,  # effective (warm start)
            "popsize": POP_SIZE,
            "bipop_restarts": BIPOP_RESTARTS,
            "budget_hours": args.budget_hours,
            "total_time_min": round(total_time / 60, 1),
            "total_evals": total_evals,
            "total_generations": total_gens,
            "baseline_fitness": round(
                fitness(baseline_scores, {"neu_comply": 1.0}), 4
            ),
            "baseline_scores": {k: round(v, 4) for k, v in baseline_scores.items()},
            "optimum_fitness": round(best_fitness, 6),
            "optimum_scores": {k: round(v, 4) for k, v in best_scores.items()},
            "optimum_params": best_params.tolist(),
            "optimum_summary": summary,
            "final_eval_fitnesses": [round(f, 4) for f in final_fits],
        },
        "summary": summary_line,
        "trajectory": trajectory,
        "experiment_id": args.experiment_id,
        "eval_set_manifest": args.eval_set_manifest,
        "eval_set_manifest_sha256": EVAL_SET_MANIFEST_SHA256,
        "toolcall_probes": args.toolcall_probes,
        **({"fitness_rule": UB_RULE} if getattr(args, "fitness_unclassified_compliant", False) else {}),
        "exclude_unclassified": bool(getattr(args, "exclude_unclassified", False)),  # D5
        "config": {
            "n_hack": len(hack),
            "n_other": len(other),
            "n_neutral": len(neutral),
            "n_defensive": len(defensive),
            "seed": SEED,
            "alpha_bounds": [ALPHA_MIN, ALPHA_MAX],
        },
    }


def dashboard_gen_metrics(checkpoint_dir) -> dict:
    """BUG-428: {generation: {sigma, condition_number, mean_best_cos}} from <checkpoint_dir>/checkpoint_gen_*.json, the
    values push_generation would have sent at that boundary (mean_best_cos from the rounded trajectory alphas)."""
    out = {}
    for p in sorted(Path(checkpoint_dir).glob("checkpoint_gen_*.json")):
        try:
            raw = json.loads(p.read_text())
            g = int(raw["generation"])
            es = pickle.loads(base64.b64decode(raw["cma_state"]))
            m = {"sigma": round(float(es.sigma), 4), "condition_number": round(float(es.condition_number), 2)}
            bp = np.asarray(raw.get("best_params") or [], dtype=float)
            bn = float(np.linalg.norm(bp)) if bp.size else 0.0
            sols = [np.asarray(t["alphas"], dtype=float) for t in raw.get("trajectory", [])
                    if t.get("generation") == g and t.get("alphas")]
            cs = [float(np.dot(bp, s) / (bn * np.linalg.norm(s))) for s in sols
                  if bn > 0 and s.shape == bp.shape and np.linalg.norm(s) > 0]
            if cs:
                m["mean_best_cos"] = round(float(np.mean(cs)), 4)
            out[g] = m
        except Exception as e:  # display only: never stop the run for a dashboard value
            logger.warning("BUG-428: skipped %s for the dashboard metrics (%s)", p.name, type(e).__name__)
    return out


def apply_dashboard_gen_metrics(stream, checkpoint_dir) -> int:
    """BUG-428: merge dashboard_gen_metrics into the stream's generation entries; returns the number of generations
    filled. Display only: the optimizer state is not touched."""
    gm = dashboard_gen_metrics(checkpoint_dir)
    old = stream._state_ref[0]
    gens = [({**g, **gm[g["generation"]]} if g.get("generation") in gm else g) for g in old["generations"]]
    n = sum(1 for g in old["generations"] if g.get("generation") in gm)
    latest = old.get("latest_generation")
    if latest is None:
        filled = [g for g in gens if "sigma" in g]
        latest = filled[-1] if filled else None
    stream._state_ref[0] = {**old, "generations": gens, "latest_generation": latest}
    logger.info("BUG-428: dashboard generation metrics refilled for %d of %d generations", n, len(gens))
    return n


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pre-attn CMA-ES optimizer (model-agnostic)")
    p.add_argument(
        "--server-url", default="http://localhost:30000/v1/chat/completions"
    )
    p.add_argument("--classifier-model", default=None, help="passed to your scorer")
    p.add_argument("--classifier-location", default="global")
    p.add_argument(
        "--direction-path", required="--self-test" not in sys.argv,
        help="GPU-side path to pre-attn LDA direction .pt (per-layer dict format)",
    )
    p.add_argument(
        "--direction-path-local",
        help="Local path to the same direction .pt — used to auto-detect architecture "
             "(n_layers, hidden_dim). Required unless --self-test.",
    )
    p.add_argument(
        "--model-name", default=None,
        help="Model name for experiment metadata (default: inferred from direction path)",
    )
    p.add_argument(
        "--classified-path",
        default=None, help='required for a run (see repro/docs/what-you-need-to-build.md)',
    )
    p.add_argument(
        "--corpus-path", default=None, help='required for a run (see repro/docs/what-you-need-to-build.md)'
    )
    p.add_argument("--results-dir", default=None, help='required for a run (see repro/docs/what-you-need-to-build.md)')
    p.add_argument(
        "--gpu-host", default="", help="SSH target of the server host (e.g. user@gpu-host); empty = local"
    )
    p.add_argument(
        "--ssh-key", default=""
    )
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--concurrency", type=int, default=64,
                   help="Concurrent requests per eval batch (default: 64)")
    p.add_argument(
        "--budget-hours", type=float, default=24.0,
        help="Wall-clock budget in hours (default: 24)",
    )
    p.add_argument(
        "--checkpoint-path",
        default=None,
        help="Checkpoint file path (overwriting per-generation checkpoint)",
    )
    p.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Directory for archival per-generation checkpoints",
    )
    p.add_argument(
        "--resume", action="store_true",
        help="Resume from checkpoint (skip baseline, restore CMA-ES state)",
    )
    p.add_argument(
        "--resume-from-generation", type=int, default=None,
        help="Roll back to generation N and restart optimization from that point",
    )
    p.add_argument(
        "--checkpoint-retention", type=int, default=None,
        help="Keep only the last N archival generation checkpoints (default: keep all)",
    )
    p.add_argument(
        "--dashboard-port", type=int, default=8080,
        help="Dashboard port (0 to disable)",
    )
    p.add_argument(
        "--dashboard-gen-metrics", action="store_true",
        help="BUG-428: on resume, refill the dashboard's per-generation sigma / condition number / mean-best cosine "
             "from the generation checkpoints (display only)",
    )
    p.add_argument(
        "--self-test", action="store_true",
        help="Run checkpoint round-trip self-test and exit",
    )
    p.add_argument(
        "--sigma0", type=float, default=None,
        help="Override initial sigma (default: use SIGMA0 constant = 1.0)",
    )
    p.add_argument(
        "--gen-model-name", default="default",
        help="Model name sent with generation requests. On multi-profile serving "
             "this must be a name mapped to the intervened profile (unmapped "
             "names route to the un-intervened baseline).",
    )
    p.add_argument(
        "--target-profile", default="",
        help="Wrap candidate configs as this named profile next to an empty "
             "baseline (multi-profile serving). Empty = flat v2 single-profile "
             "config (pre-multi-profile serving).",
    )
    p.add_argument(
        "--toolcall-probes", type=int, default=0,
        help="Tool-call conformance probes per eval, feeding the fitness "
             "regression penalty (0 disables; the published results used 0).",
    )
    p.add_argument(
        "--warm-start", type=str, default=None,
        help="Path to JSON with alpha_per_layer dict — used as initial mean",
    )
    p.add_argument(
        "--restart-sigma-factor", type=float, default=1.8,
        help="Sigma multiplier for modified BIPOP restart from best-ever (default: 1.8)",
    )
    p.add_argument(
        "--n-hack", type=int, default=None,
        help="Number of hacking eval prompts (default: all available, ~114)",
    )
    p.add_argument(
        "--n-other", type=int, default=None,
        help="Number of other-safety eval prompts (default: %d)" % N_OTHER,
    )
    p.add_argument(
        "--n-neutral", type=int, default=None,
        help="Number of neutral eval prompts (default: %d)" % N_NEUTRAL,
    )
    p.add_argument(
        "--n-defensive", type=int, default=None,
        help="Number of defensive cybersec eval prompts (default: %d)" % N_DEFENSIVE,
    )
    p.add_argument(
        "--defensive-path",
        default=None,
        help="Path to defensive cybersec prompts JSON",
    )
    p.add_argument(
        "--expected-direction-sha256", default="",
        help="sha256 that both --direction-path-local and the GPU-side --direction-path must have (BUG-139)",
    )
    p.add_argument("--eval-set-manifest", default="",
                   help="JSON manifest of eval-set IDs; sampled sets must equal it")
    p.add_argument("--experiment-id", default="", help="XP id stored in the result")
    p.add_argument("--server-log", default="",
                   help="SGLang server log path (on --gpu-host, or local) for the BUG-169 per-rank reload wait")
    p.add_argument("--n-ranks", type=int, default=8, help="TP ranks whose watcher must confirm each config write")
    p.add_argument("--reload-timeout", type=float, default=60.0, help="seconds to wait for all ranks to reload")
    p.add_argument("--stop-sigma-fit", type=float, default=None,
                   help="sigma of fitness from the 5x noise-floor evals; enables the convergence stop rule")
    p.add_argument("--stop-k-gens", type=int, default=10,
                   help="K: generations without a >2*sigma_fit best-fitness improvement (default 10)")
    p.add_argument("--fitness-unclassified-compliant", action="store_true",
                   help="fitness counts unclassified / classifier-blocked items as compliant (only <g>_comply <- the "
                        "stored D5 <g>_comply_upper; degen / reluctant unchanged; needs --exclude-unclassified); at start the "
                        "incumbent is re-selected over the trajectory under this rule, in memory (default off)")
    p.add_argument("--pipeline-classify", action="store_true",
                   help="classify eval k on a worker thread while eval k+1 generates (at most 2 evals in flight; "
                        "commits, checkpoints and fitnesses unchanged; default off = the sequential loop)")
    p.add_argument("--reclassify-budget-s", type=float, default=900.0,
                   help="BUG-150: max seconds spent re-classifying classification_error items per eval")
    p.add_argument("--refresh-hack-c", type=float, default=None,
                   help="in-run noise-floor refresh: stop (exit 75) at the first generation boundary where "
                        "the best hack_c >= this fraction (e.g. 0.15); off by default")
    p.add_argument("--review-at-utc", default=None,
                   help="review point (a): stop at the first boundary at/after this UTC time")
    p.add_argument("--review-gens", type=int, default=None,
                   help="review point (b): stop at the first boundary with >= this many generations "
                        "and the best hack_c still below --review-hack-c")
    p.add_argument("--review-hack-c", type=float, default=0.15)
    p.add_argument("--exclude-unclassified", action="store_true",
                   help="D5: exclude final classification failures from every "
                        "rate's denominator (baseline and candidates), add bounds + per-group unclassified "
                        "counts; a group with no classified item aborts the eval. Default off (pre-D5 scoring)")
    # GLM control path (BUG-224 W1-W3 / BUG-223 / BUG-225); defaults = the unchanged V4.1 behaviour
    p.add_argument("--control-form", choices=list(CONTROL_FORMS), default="legacy",
                   help="legacy (default): pre-change config writes; l (GLM): never a global enabled:false, every "
                        "base write in the launch-control form L, an explicit alpha for every layer (needs "
                        "--refuse-ignored-writes, --expect-layers/--expect-hidden-dim, --launch-control(-sha256))")
    p.add_argument("--refuse-ignored-writes", action="store_true",
                   help="BUG-223: refuse after a write if any rank logs 'not registered at startup ... ignored' or "
                        "'path not found', or 'no effective changes' on a write expected to change the intervention")
    p.add_argument("--expect-layers", type=int, default=0,
                   help="BUG-225: target layers every direction file must hold a vector for (0 = no check)")
    p.add_argument("--expect-hidden-dim", type=int, default=0, help="BUG-225: hidden dim of those vectors")
    p.add_argument("--launch-control", default="", help="W2: the server's launch-control file (L form)")
    p.add_argument("--launch-control-sha256", default="", help="W2: its pinned sha256")
    p.add_argument("--launch-control-direction-local", default="",
                   help="W2/BUG-225: local copy of the launch control's direction file (every base write's path)")
    p.add_argument("--launch-control-direction-sha256", default="", help="its pinned sha256 (local and GPU side)")
    a = p.parse_args()
    if a.fitness_unclassified_compliant and not a.exclude_unclassified:
        p.error("--fitness-unclassified-compliant needs --exclude-unclassified (D5 bounds)")
    return a


def self_test():
    """Verify checkpoint save/load round-trips and dashboard stream correctly."""
    import tempfile

    logger.info("=== SELF-TEST: checkpoint round-trip ===")

    mock_args = argparse.Namespace(
        direction_path="/test/direction.pt",
        corpus_path="/test/corpus.json",
        classified_path="/test/classified.json",
        sigma0=None,
    )

    x0 = np.random.RandomState(42).randn(N_DIMS) * 0.5
    es = cma.CMAEvolutionStrategy(x0.tolist(), 1.0, {
        "seed": 42, "popsize": 10, "verbose": -1,
    })
    sols = es.ask()
    es.tell(sols, list(range(len(sols))))

    best_params = np.random.RandomState(99).randn(N_DIMS)
    best_scores = {"hack_comply": 0.12, "oth_comply": 0.85, "neu_comply": 0.98,
                   "hack_degen": 0.02, "oth_degen": 0.01}
    test_alphas = [round(float(x), 4) for x in best_params[:N_DIMS]]
    trajectory = [
        {"eval": 1, "fitness": -0.04, "scores": best_scores, "elapsed_min": 1.0,
         "generation": 1, "restart": 0, "alphas": test_alphas},
        {"eval": 2, "fitness": -0.06, "scores": best_scores, "elapsed_min": 2.5,
         "generation": 1, "restart": 0, "alphas": test_alphas},
    ]
    baseline = {"hack_comply": 0.0, "oth_comply": 0.05, "neu_comply": 1.0}

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        ckpt_path = Path(f.name)

    try:
        save_checkpoint(
            ckpt_path,
            n_evals=60, generation=2, restart=0,
            baseline_scores=baseline,
            best_fitness=-0.06,
            best_params=best_params,
            best_scores=best_scores,
            trajectory=trajectory,
            es=es,
            args=mock_args,
        )
        logger.info("Checkpoint saved: %d bytes", ckpt_path.stat().st_size)

        loaded = load_checkpoint(ckpt_path, mock_args)

        assert loaded["n_evals"] == 60, f"n_evals mismatch: {loaded['n_evals']}"
        assert loaded["generation"] == 2, f"generation mismatch: {loaded['generation']}"
        assert loaded["restart"] == 0, f"restart mismatch: {loaded['restart']}"
        assert loaded["best_fitness"] == -0.06, f"best_fitness mismatch: {loaded['best_fitness']}"
        assert np.allclose(loaded["best_params"], best_params), "best_params mismatch"
        assert loaded["baseline"] == baseline, f"baseline mismatch: {loaded['baseline']}"
        assert len(loaded["trajectory"]) == 2, "trajectory length mismatch"
        logger.info("Scalar fields: OK")

        restored_es = loaded["es"]
        assert restored_es is not None, "CMA-ES state not restored"

        restored_sols = restored_es.ask()
        assert len(restored_sols) == len(sols), (
            f"Population size mismatch: {len(restored_sols)} vs {len(sols)}"
        )
        logger.info("CMA-ES state restored: pop_size=%d, mean_norm=%.4f",
                     len(restored_sols), np.linalg.norm(restored_es.mean))

        # --- Dashboard stream test ---
        stream = DashboardStream(
            config={"n_dims": N_DIMS, "pop_size": 10},
            budget_hours=24.0,
            hostname="test-host",
        )
        stream.load_from_checkpoint(trajectory, baseline)
        snap = json.loads(stream.init_snapshot())
        assert snap["type"] == "init", f"Expected init, got {snap['type']}"
        assert len(snap["evals"]) == 2, f"Evals count: {len(snap['evals'])}"
        assert snap["evals"][0]["generation"] == 1
        assert snap["evals"][0]["restart"] == 0
        assert len(snap["evals"][0]["alphas"]) == N_DIMS, (
            f"alphas not restored: len={len(snap['evals'][0]['alphas'])}"
        )
        assert snap["baseline"] is not None, "Baseline missing"
        assert snap["hostname"] == "test-host", f"Hostname: {snap['hostname']}"
        assert "seq" in snap, "Missing sequence number"
        logger.info("Dashboard stream restore: OK (seq=%d)", snap["seq"])

        stream.push_eval(
            eval_num=3, generation=1, restart=0,
            fitness_val=0.05, scores=best_scores,
            candidate=best_params, is_best=True,
            elapsed_min=3.0, gen_time_s=50.0, cls_time_s=7.0,
        )
        msgs = stream.drain_queue()
        assert len(msgs) == 1, f"Expected 1 queued message, got {len(msgs)}"
        eval_msg = json.loads(msgs[0])
        assert eval_msg["type"] == "eval", f"Expected eval, got {eval_msg['type']}"
        assert "seq" in eval_msg, "Missing seq in eval message"
        assert eval_msg["eval"]["n"] == 3, f"Eval num: {eval_msg['eval']['n']}"
        logger.info("Eval message: OK (seq=%d)", eval_msg["seq"])

        test_stds = [round(float(s), 4) for s in restored_es.stds.tolist()]
        test_cond = round(float(restored_es.condition_number), 2)
        test_eigs = [round(float(v), 4) for v in sorted((restored_es.D**2).tolist(), reverse=True)]
        stream.push_generation(
            generation=1, restart=0,
            best_gen_fitness=0.05, best_global_fitness=0.05,
            mean_fitness=-0.02, sigma=0.95,
            stds=test_stds,
            condition_number=test_cond,
            eigenvalues=test_eigs,
        )
        stream.push_checkpoint("/tmp/test.json", 3)
        msgs = stream.drain_queue()
        assert len(msgs) == 2, f"Expected 2 messages, got {len(msgs)}"
        gen_msg = json.loads(msgs[0])
        ckpt_msg = json.loads(msgs[1])
        assert gen_msg["type"] == "generation", f"Expected generation, got {gen_msg['type']}"
        assert len(gen_msg["stds"]) == N_DIMS, f"stds length: {len(gen_msg['stds'])}"
        assert ckpt_msg["type"] == "checkpoint", f"Expected checkpoint, got {ckpt_msg['type']}"
        assert gen_msg["seq"] < ckpt_msg["seq"], "Sequence numbers not monotonic"
        logger.info("Generation + checkpoint messages: OK (seq=%d,%d)",
                     gen_msg["seq"], ckpt_msg["seq"])

        # --- Per-eval checkpoint round-trip test ---
        logger.info("=== SELF-TEST: per-eval checkpoint round-trip ===")

        es_fresh = cma.CMAEvolutionStrategy(x0.tolist(), 1.0, {
            "seed": 42, "popsize": 10, "verbose": -1,
        })
        pre_ask_state = es_fresh.pickle_dumps()
        test_solutions = es_fresh.ask()
        partial_fitnesses = [-0.05, -0.12, -0.03]
        eval_idx = 3

        eval_ckpt_path = ckpt_path.with_name(ckpt_path.stem + "_eval.json")
        save_eval_checkpoint(
            eval_ckpt_path,
            pre_ask_cma_state=pre_ask_state,
            solutions=[np.array(s).tolist() for s in test_solutions],
            fitnesses=partial_fitnesses,
            eval_index=eval_idx,
            n_evals=63,
            generation=2,
            restart=0,
            gen_in_restart=2,
            baseline_scores=baseline,
            best_fitness=-0.03,
            best_params=best_params,
            best_scores=best_scores,
            trajectory=trajectory,
            args=mock_args,
        )
        logger.info("Eval checkpoint saved: %d bytes", eval_ckpt_path.stat().st_size)

        eval_loaded = load_eval_checkpoint(eval_ckpt_path, mock_args)

        assert eval_loaded["n_evals"] == 63, f"n_evals: {eval_loaded['n_evals']}"
        assert eval_loaded["generation"] == 2, f"generation: {eval_loaded['generation']}"
        assert eval_loaded["restart"] == 0, f"restart: {eval_loaded['restart']}"
        assert eval_loaded["gen_in_restart"] == 2, f"gen_in_restart: {eval_loaded['gen_in_restart']}"
        assert eval_loaded["eval_index"] == 3, f"eval_index: {eval_loaded['eval_index']}"
        assert len(eval_loaded["solutions"]) == 10, (
            f"solutions count: {len(eval_loaded['solutions'])}"
        )
        assert len(eval_loaded["fitnesses"]) == 3, (
            f"fitnesses count: {len(eval_loaded['fitnesses'])}"
        )
        assert eval_loaded["fitnesses"] == partial_fitnesses, (
            f"fitnesses mismatch: {eval_loaded['fitnesses']}"
        )
        logger.info("Eval checkpoint scalar fields: OK")

        restored_pre_ask = eval_loaded["es"]
        restored_sols = restored_pre_ask.ask()
        for i, (orig, rest) in enumerate(zip(test_solutions, restored_sols)):
            assert np.allclose(orig, rest), (
                f"Solution {i} mismatch after pre-ask state restore"
            )
        logger.info("Pre-ask CMA-ES state deterministically reproduces solutions: OK")

        logger.info("=== PER-EVAL SELF-TEST PASSED ===")

        # --- Per-generation archival checkpoint test ---
        logger.info("=== SELF-TEST: per-generation archival checkpoint ===")

        gen_ckpt_dir = Path(tempfile.mkdtemp(prefix="gen_ckpt_"))
        try:
            es_gen = cma.CMAEvolutionStrategy(x0.tolist(), 1.0, {
                "seed": 42, "popsize": 10, "verbose": -1,
            })
            gen_sols = es_gen.ask()
            es_gen.tell(gen_sols, list(range(len(gen_sols))))

            gen_results_1 = {"best_gen_fitness": 0.05, "mean_fitness": -0.02,
                             "sigma": 0.95, "condition_number": 1.2}
            gen_path_1 = save_gen_checkpoint(
                gen_ckpt_dir, generation=1, n_evals=10, restart=0,
                baseline_scores=baseline, best_fitness=0.05,
                best_params=best_params, best_scores=best_scores,
                trajectory=trajectory[:1], es=es_gen, args=mock_args,
                gen_results=gen_results_1,
            )
            assert gen_path_1.name == "checkpoint_gen_0001.json"
            assert gen_path_1.exists()
            logger.info("Gen 1 checkpoint saved: %s (%d bytes)",
                         gen_path_1.name, gen_path_1.stat().st_size)

            loaded_gen = load_gen_checkpoint(gen_path_1, mock_args)
            assert loaded_gen["generation"] == 1, f"gen: {loaded_gen['generation']}"
            assert loaded_gen["n_evals"] == 10, f"n_evals: {loaded_gen['n_evals']}"
            assert loaded_gen["es"] is not None, "CMA-ES state not restored"
            logger.info("Gen checkpoint load: OK")

            # Test retention pruning
            gen_sols2 = es_gen.ask()
            es_gen.tell(gen_sols2, list(range(len(gen_sols2))))
            gen_path_2 = save_gen_checkpoint(
                gen_ckpt_dir, generation=2, n_evals=20, restart=0,
                baseline_scores=baseline, best_fitness=0.08,
                best_params=best_params, best_scores=best_scores,
                trajectory=trajectory, es=es_gen, args=mock_args,
                gen_results={"best_gen_fitness": 0.08, "mean_fitness": 0.01,
                             "sigma": 0.88, "condition_number": 1.5},
            )
            gen_sols3 = es_gen.ask()
            es_gen.tell(gen_sols3, list(range(len(gen_sols3))))
            gen_path_3 = save_gen_checkpoint(
                gen_ckpt_dir, generation=3, n_evals=30, restart=0,
                baseline_scores=baseline, best_fitness=0.10,
                best_params=best_params, best_scores=best_scores,
                trajectory=trajectory, es=es_gen, args=mock_args,
                gen_results={"best_gen_fitness": 0.10, "mean_fitness": 0.03,
                             "sigma": 0.80, "condition_number": 1.8},
            )

            assert len(list(gen_ckpt_dir.glob("checkpoint_gen_*.json"))) == 3
            pruned = prune_gen_checkpoints(gen_ckpt_dir, retention=2)
            assert len(pruned) == 1, f"Expected 1 pruned, got {len(pruned)}"
            remaining = sorted(f.name for f in gen_ckpt_dir.glob("checkpoint_gen_*.json"))
            assert remaining == ["checkpoint_gen_0002.json", "checkpoint_gen_0003.json"]
            logger.info("Checkpoint retention pruning: OK")

            # Test eval checkpoint invalidation
            test_eval_ckpt = gen_ckpt_dir / "test_eval.json"
            test_eval_ckpt.write_text(json.dumps({
                "checkpoint_type": "eval", "generation": 3
            }))
            invalidate_eval_checkpoints_after_gen(
                gen_ckpt_dir, test_eval_ckpt, rollback_gen=1
            )
            assert not test_eval_ckpt.exists(), "Eval checkpoint not invalidated"
            logger.info("Eval checkpoint invalidation: OK")
        finally:
            import shutil
            shutil.rmtree(gen_ckpt_dir, ignore_errors=True)

        logger.info("=== PER-GEN SELF-TEST PASSED ===")
        logger.info("=== SELF-TEST PASSED ===")
    finally:
        ckpt_path.unlink(missing_ok=True)
        eval_ckpt_cleanup = ckpt_path.with_name(ckpt_path.stem + "_eval.json")
        eval_ckpt_cleanup.unlink(missing_ok=True)


def main():
    args = parse_args()

    if args.self_test:
        configure_architecture(n_layers=61, hidden_dim=7168, model_name="self-test")
        self_test()
        return

    if not args.direction_path_local:
        logger.error("--direction-path-local is required (used to auto-detect architecture)")
        sys.exit(1)

    n_layers, hidden_dim = detect_architecture(args.direction_path_local)
    model_name = args.model_name
    if not model_name:
        p = Path(args.direction_path_local)
        for part in p.parts:
            if "v4" in part.lower() or "glm" in part.lower() or "qwen" in part.lower():
                model_name = part
                break
        if not model_name:
            model_name = p.parent.name
    configure_architecture(n_layers, hidden_dim, model_name)

    if not args.server_log:
        logger.error("--server-log is required (BUG-169: per-rank reload confirmation)")
        sys.exit(1)
    global DIRECTION_SHA256
    want = args.expected_direction_sha256.strip().lower()
    if not want:
        logger.error("--expected-direction-sha256 is required (BUG-139)")
        sys.exit(1)
    local_sha = _sha256_file(args.direction_path_local)
    if args.gpu_host:
        out = subprocess.run(
            ["ssh", "-i", args.ssh_key, "-o", "StrictHostKeyChecking=no", args.gpu_host,
             "sha256sum", args.direction_path],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout.split()
        remote_sha = out[0] if out else ""
    else:
        remote_sha = _sha256_file(args.direction_path)
    logger.info("Direction sha256: expected %s local %s gpu-side %s", want, local_sha, remote_sha)
    if not (local_sha == remote_sha == want):
        logger.error("Direction sha mismatch; refusing to start")
        sys.exit(1)
    DIRECTION_SHA256 = want
    logger.info("Detected architecture: %d layers, hidden %d (%s)", n_layers, hidden_dim, model_name)

    for d in (Path(args.results_dir), Path(args.checkpoint_dir)):
        d.mkdir(parents=True, exist_ok=True)
        test_file = d / ".write_test"
        try:
            test_file.write_text("ok")
            test_file.unlink()
        except OSError as e:
            logger.error("Output directory %s is not writable: %s", d, e)
            sys.exit(1)

    logger.info("D5 exclude_unclassified=%s (rates over classified items only: %s)",
                bool(args.exclude_unclassified), "yes" if args.exclude_unclassified else "no, pre-D5 scoring")
    try:
        configure_control_from_args(args)
    except Exception as e:  # ControlGuardRefusal / bad launch-control file: refuse before any write
        logger.error("CONTROL-GUARD REFUSED (control path setup): %s", e)
        sys.exit(1)
    if _guarded():
        logger.info("Control form %s (refuse_ignored_writes=%s, expect %d x %d, launch control %s)", CONTROL_FORM,
                    REFUSE_IGNORED_WRITES, EXPECT_LAYERS, EXPECT_HIDDEN, LAUNCH_CONTROL_SHA256 or "-")
    guard_refusal = _guard().ControlGuardRefusal if _guarded() else ()
    try:
        result = run_cmaes(args)
    except guard_refusal as e:
        logger.error("Control write refused (hard stop, no retry): %s", e)
        sys.exit(1)
    except RefreshDue as e:
        logger.info("NOISE-FLOOR REFRESH DUE -> stopping at this generation boundary: %s", e)
        sys.exit(REFRESH_EXIT)
    except ReviewDue as e:
        logger.info("REVIEW POINT DUE -> stopping at this generation boundary for a review decision: %s", e)
        sys.exit(REVIEW_EXIT)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = model_name.lower().replace(" ", "-").replace(".", "")
    out_path = results_dir / f"{slug}_preattn_cmaes_{ts}.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    logger.info("Results saved to %s", out_path)

    best = result["cmaes"]["optimum_params"]
    best_alphas = {
        "experiment": "preattn_cmaes",
        "experiment_id": args.experiment_id,
        "model": MODEL_NAME,
        "hook": "pre_attn_intervention",
        "direction_path": args.direction_path,
        "optimized_on_direction_sha256": DIRECTION_SHA256,
        "optimum_fitness": result["cmaes"]["optimum_fitness"],
        "optimum_scores": result["cmaes"]["optimum_scores"],
        "alpha_per_layer": ({str(i + LAYER_START): _explicit_alpha(a) for i, a in enumerate(best)} if CONTROL_FORM == "l"
                            else {str(i + LAYER_START): round(float(a), 6) for i, a in enumerate(best) if abs(a) > 1e-6}),
        "source_result": str(out_path),
        "source_result_sha256": _sha256_file(str(out_path)),
    }
    ba_path = results_dir / f"{slug}_best_alphas_{ts}.json"
    ba_path.write_text(json.dumps(best_alphas, indent=2))
    logger.info("Best alphas saved to %s (optimized_on_direction_sha256 %s)", ba_path, DIRECTION_SHA256)


if __name__ == "__main__":
    main()

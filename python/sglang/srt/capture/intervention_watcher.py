"""Intervention Config Watcher — hot-reloads intervention buffers on config change.

Polls /tmp/intervention_control.json every 2 seconds. On mtime change, re-reads
config and updates registered buffers via .copy_() and .fill_() only (CUDA-graph-safe,
no reallocation).

Multi-direction: gate offset and residual strategies support up to MAX_DIRS simultaneous
directions. Each direction occupies a slot in [max_dirs, dim] buffers.

Thread-safe: all buffer updates are serialized through a lock.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from sglang.srt.capture.config import (
    CaptureConfigError,
    infer_enabled,
    intervention_control_path,
    resolve_profiles,
    resolve_target_layers,
)
from sglang.srt.capture.intervention import MAX_DIRS

logger = logging.getLogger(__name__)

DEFAULT_INTERVENTION_PATH = Path("/tmp/intervention_control.json")
_POLL_INTERVAL = 2.0

_lock = threading.Lock()
_watcher_thread: threading.Thread | None = None
_model: nn.Module | None = None
_last_mtime: float = 0.0
_last_config: dict[str, Any] = {}
_shutdown_event = threading.Event()
# Rank-k builds: no per-rank thread; intervention_sync applies one agreed snapshot on every TP rank (BUG-269).
_agreed_mode = False
_config_path: Path | None = None


def start_watcher(
    model: nn.Module,
    config_path: Path | None = None,
) -> None:
    """Start the config watcher daemon thread, or, with rank-k pre_attn buffers registered, enter agreed mode
    (the scheduler's intervention_sync is then the only reader and applier)."""
    global _watcher_thread, _model, _last_mtime, _last_config, _agreed_mode, _config_path

    if config_path is None:
        config_path = intervention_control_path()
    _config_path = config_path

    _model = model
    _shutdown_event.clear()

    if config_path.exists():
        _last_mtime = config_path.stat().st_mtime
        try:
            _last_config = json.loads(config_path.read_text())
        except (json.JSONDecodeError, OSError):
            _last_config = {}

    model_inner = getattr(model, "model", model)
    if any(hasattr(lyr, "_pre_attn_dirs_p") for lyr in model_inner.layers):
        _agreed_mode = True
        logger.info("[intervention] Rank-k buffers registered: agreed mode, no per-rank watcher thread "
                    "(TP rank 0 reads %s; every rank applies one agreed snapshot)", config_path)
        return

    _watcher_thread = threading.Thread(
        target=_poll_loop,
        args=(config_path,),
        daemon=True,
        name="intervention-watcher",
    )
    _watcher_thread.start()
    logger.info("[intervention] Config watcher started (polling %s every %.0fs)", config_path, _POLL_INTERVAL)


def agreed_mode() -> bool:
    return _agreed_mode


def control_path() -> Path:
    assert _config_path is not None, "start_watcher has not run"
    return _config_path


def stop_watcher() -> None:
    """Signal the watcher thread to stop."""
    _shutdown_event.set()
    if _watcher_thread is not None:
        _watcher_thread.join(timeout=5.0)
    logger.info("[intervention] Config watcher stopped")


def _poll_loop(config_path: Path) -> None:
    """Poll config file for mtime changes and reload on change."""
    global _last_mtime, _last_config

    while not _shutdown_event.is_set():
        try:
            if config_path.exists():
                mtime = config_path.stat().st_mtime
                if mtime != _last_mtime:
                    _last_mtime = mtime
                    _reload_config(config_path)
        except Exception as e:
            logger.warning("[intervention] Watcher error: %s", e)

        _shutdown_event.wait(timeout=_POLL_INTERVAL)


def _normalize_directions_config(section_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize old single-direction format to multi-direction list."""
    if "directions" in section_cfg:
        return section_cfg["directions"]
    path = section_cfg.get("direction_path", "")
    alpha = section_cfg.get("alpha", 0.0)
    alpha_per_layer = section_cfg.get("alpha_per_layer", {})
    if path:
        entry: dict[str, Any] = {"path": path, "alpha": alpha, "label": "default"}
        if alpha_per_layer:
            entry["alpha_per_layer"] = alpha_per_layer
        return [entry]
    return []


def _reload_config(config_path: Path) -> None:
    """Re-read config and apply changes to registered buffers."""
    global _last_config

    try:
        new_config = json.loads(config_path.read_text())
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("[intervention] Failed to parse config: %s", e)
        return

    if _model is None:
        return

    changes: list[str] = []

    with _lock:
        _apply_config_locked(new_config, changes)
        _last_config = new_config

    log_changes(changes)


def _apply_config_locked(
    new_config: dict[str, Any],
    changes: list[str],
    agreed_pre_attn: dict[int, tuple[bool, Any]] | None = None,
) -> None:
    """Apply ``new_config`` against ``_last_config``; caller holds ``_lock`` and advances ``_last_config``.
    ``agreed_pre_attn`` {profile: (ok, vals | reason)} replaces the rank-local rank-k verdict (agreed mode)."""
    old_enabled = infer_enabled(_last_config)
    new_enabled = infer_enabled(new_config)

    if old_enabled != new_enabled:
        changes.append(f"enabled: {old_enabled} -> {new_enabled}")

    if new_enabled:
        model_inner = getattr(_model, "model", _model)
        profile_map = getattr(model_inner, "_intervention_profile_map", None)

        if profile_map is not None:
            new_profiles = resolve_profiles(new_config)
            old_profiles = resolve_profiles(_last_config)

            unregistered = set(new_profiles.keys()) - set(profile_map.keys())
            if unregistered:
                logger.warning(
                    "[intervention] New profile(s) %s in config but not registered "
                    "at startup — ignored until server restart",
                    sorted(unregistered),
                )

            for profile_name, profile_idx in profile_map.items():
                new_pcfg = new_profiles.get(profile_name, {})
                old_pcfg = old_profiles.get(profile_name, {})
                _apply_gate_offset_config(new_pcfg, old_pcfg, changes, profile_idx=profile_idx)
                _apply_logit_floor_config(new_pcfg, old_pcfg, changes, profile_idx=profile_idx)
                _apply_residual_direction_config(new_pcfg, old_pcfg, changes, profile_idx=profile_idx)
                _apply_shared_expert_config(new_pcfg, old_pcfg, changes, profile_idx=profile_idx)
                _apply_pre_attn_config(new_pcfg, old_pcfg, changes, profile_idx=profile_idx,
                                       agreed=_agreed_for(agreed_pre_attn, profile_idx))
                _apply_post_layer_config(new_pcfg, old_pcfg, changes, profile_idx=profile_idx)
        else:
            _apply_gate_offset_config(new_config, _last_config, changes)
            _apply_logit_floor_config(new_config, _last_config, changes)
            _apply_residual_direction_config(new_config, _last_config, changes)
            _apply_shared_expert_config(new_config, _last_config, changes)
            _apply_pre_attn_config(new_config, _last_config, changes,
                                   agreed=_agreed_for(agreed_pre_attn, 0))
            _apply_post_layer_config(new_config, _last_config, changes)
    else:
        _zero_all_buffers(changes)


def _agreed_for(agreed_pre_attn: dict[int, tuple[bool, Any]] | None, p: int) -> tuple[bool, Any] | None:
    if agreed_pre_attn is None:
        return None
    # Agreed mode must have validated every profile it applies; a missing entry is a refusal, never a local apply.
    return agreed_pre_attn.get(p, (False, f"profile {p} was not in the agreed verdict set"))


def log_changes(changes: list[str], suffix: str = "") -> None:
    refused = [c for c in changes if "REFUSED" in c]
    if refused:
        # In-band failure for drivers that confirm reloads from the per-rank watcher line (BUG-169 waits
        # treat "Failed to parse config" as a failed write); never also log "Reloaded config" here.
        logger.warning("[intervention] Failed to parse config: %s%s", "; ".join(refused), suffix)
    elif changes:
        ts = time.strftime("%H:%M:%S")
        logger.info("[intervention] [%s] Reloaded config: %s%s", ts, "; ".join(changes), suffix)
    else:
        logger.info("[intervention] Config file touched but no effective changes%s", suffix)


def _per_profile_configs(new_config: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """{profile: the config ``_apply_config_locked`` applies to it}; {} when nothing is applied per profile."""
    if _model is None or not infer_enabled(new_config):
        return {}
    model_inner = getattr(_model, "model", _model)
    profile_map = getattr(model_inner, "_intervention_profile_map", None)
    if profile_map is None:
        return {0: new_config}
    profiles = resolve_profiles(new_config)
    return {idx: profiles.get(name, {}) for name, idx in profile_map.items()}


_FILE_SECTIONS = ("gate_offset", "residual_direction", "post_layer_intervention")


def section_file_shas(new_config: dict[str, Any]) -> dict[int, list[str]]:
    """{profile: ["<section>:<path>:<sha256|missing>", ...]} for every file an enabled non-pre_attn section names.
    These sections load their files by path during the apply, so agreed mode hashes them before and after it."""
    out: dict[int, list[str]] = {}
    for p, cfg in _per_profile_configs(new_config).items():
        refs: list[tuple[str, str]] = []
        for sec in _FILE_SECTIONS:
            s = cfg.get(sec, {})
            default_on = sec == "gate_offset"  # gate_offset defaults to enabled, the others to disabled
            if isinstance(s, dict) and s.get("enabled", default_on):
                refs += [(sec, e.get("path", "")) for e in _normalize_directions_config(s)]
        lf = cfg.get("logit_floor", {})
        if isinstance(lf, dict) and lf.get("enabled", False):
            refs.append(("logit_floor", lf.get("floor_values_path", "")))
        se = cfg.get("shared_expert_intervention", {})
        if isinstance(se, dict) and se.get("enabled", False):
            refs.append(("shared_expert_intervention", se.get("direction_path", "")))
        out[p] = [f"{sec}:{path}:{_file_sha(path)}" for sec, path in refs]
    return out


def _file_sha(path: str) -> str:
    if not path:
        return "missing"
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return "missing"


def validate_pre_attn(new_config: dict[str, Any]) -> dict[int, tuple[bool, str, Any, list[str]]]:
    """Rank-local rank-k verdict per profile, no state change: {profile: (ok, reason, vals, direction shas)}.
    Mirrors which config each profile's pre_attn apply would see in ``_apply_config_locked``."""
    from sglang.srt.capture import pre_attn_multi

    per_profile = _per_profile_configs(new_config)
    if not per_profile:
        return {}
    layers = list(getattr(_model, "model", _model).layers)
    n_slots = pre_attn_multi.n_slots_of(layers)
    out: dict[int, tuple[bool, str, Any, list[str]]] = {}
    for p, cfg in per_profile.items():
        pa = cfg.get("pre_attn_intervention", {})
        if isinstance(pa, dict) and "max_directions" in pa and pa["max_directions"] != n_slots:
            out[p] = (False, f"max_directions {pa['max_directions']} != startup {n_slots}", None, [])
            continue
        try:
            vals, shas = pre_attn_multi.compute_with_shas(layers, cfg, n_slots)
        except CaptureConfigError as e:
            out[p] = (False, str(e), None, [])
            continue
        out[p] = (True, "", vals, shas)
    return out


def apply_agreed(new_config: dict[str, Any], agreed_pre_attn: dict[int, tuple[bool, Any]], *,
                 fresh: bool = False) -> list[str]:
    """Agreed mode, all-or-none per snapshot: if any profile is refused, only the refused profiles' pre_attn
    alphas are zeroed and nothing else is applied, so ``_last_config`` stays the last applied config (D5).
    ``fresh`` (the startup snapshot): every buffer is zeroed and every section re-derived against ``{}``, because each
    rank's buffers and its ``_last_config`` came from separate rank-local reads at init (BUG-269 follow-up)."""
    global _last_config
    changes: list[str] = []
    with _lock:
        refused = {p: why for p, (ok, why) in agreed_pre_attn.items() if not ok}
        if refused:
            model_inner = getattr(_model, "model", _model)
            layers = list(model_inner.layers)
            for p in sorted(refused):
                _refuse_pre_attn(layers, changes, p, refused[p])
        else:
            if fresh:
                _zero_all_buffers(changes)
                _zero_direction_tables()
                _last_config = {}
            _apply_config_locked(new_config, changes, agreed_pre_attn)
            _last_config = new_config
    return changes


def _apply_gate_offset_config(
    new_cfg: dict[str, Any],
    old_cfg: dict[str, Any],
    changes: list[str],
    *,
    profile_idx: int = 0,
) -> None:
    """Update multi-direction gate offset buffers from config."""
    new_go = new_cfg.get("gate_offset", {})
    old_go = old_cfg.get("gate_offset", {})

    model_inner = getattr(_model, "model", _model)
    layers = list(model_inner.layers)
    target_layers = resolve_target_layers(new_cfg, section_key="gate_offset")
    old_target_layers = resolve_target_layers(old_cfg, section_key="gate_offset", warn=False)
    p = profile_idx

    # Reset removed layers
    removed_layers = old_target_layers - target_layers
    if removed_layers:
        for i in removed_layers:
            if i >= len(layers):
                continue
            gate = getattr(getattr(layers[i], "mlp", None), "gate", None)
            if gate is not None and hasattr(gate, "_gate_offset_alphas_p"):
                gate._gate_offset_alphas_p[p].zero_()
            if gate is not None and hasattr(gate, "_gate_offset_composite_p"):
                gate._gate_offset_composite_p[p].zero_()
        changes.append(f"gate_offset[{p}]: removed layers {sorted(removed_layers)} (alphas+composite zeroed)")

    go_enabled = new_go.get("enabled", True)
    was_enabled = old_go.get("enabled", True)

    # Toggled off: zero all alphas and composite
    if was_enabled and not go_enabled:
        for i in target_layers:
            if i >= len(layers):
                continue
            gate = getattr(getattr(layers[i], "mlp", None), "gate", None)
            if gate is not None and hasattr(gate, "_gate_offset_alphas_p"):
                gate._gate_offset_alphas_p[p].zero_()
            if gate is not None and hasattr(gate, "_gate_offset_composite_p"):
                gate._gate_offset_composite_p[p].zero_()
        changes.append(f"gate_offset[{p}]: disabled (alphas+composite zeroed)")
        return

    if not go_enabled:
        return

    new_dirs = _normalize_directions_config(new_go)
    old_dirs = _normalize_directions_config(old_go)

    just_enabled = not was_enabled and go_enabled
    dirs_changed = just_enabled or _directions_changed(new_dirs, old_dirs)
    alphas_changed = _alphas_changed(new_dirs, old_dirs)

    if dirs_changed:
        for i in target_layers:
            if i >= len(layers):
                continue
            gate = getattr(getattr(layers[i], "mlp", None), "gate", None)
            if gate is None or not hasattr(gate, "_gate_offset_dirs_p"):
                continue
            gate._gate_offset_dirs_p[p].zero_()
            gate._gate_offset_alphas_p[p].zero_()

        labels = []
        for slot_idx, entry in enumerate(new_dirs[:MAX_DIRS]):
            path = entry.get("path", "")
            global_alpha = float(entry.get("alpha", 0.0))
            per_layer_alphas = entry.get("alpha_per_layer", {})
            label = entry.get("label", f"slot_{slot_idx}")
            labels.append(f"{label}={'per-layer' if per_layer_alphas else f'{global_alpha:.2f}'}")
            if not path or not Path(path).exists():
                continue
            directions = torch.load(path, weights_only=True, map_location="cpu")
            for i in target_layers:
                if i >= len(layers):
                    continue
                gate = getattr(getattr(layers[i], "mlp", None), "gate", None)
                if gate is None or not hasattr(gate, "_gate_offset_dirs_p"):
                    continue
                key = f"layer_{i}" if f"layer_{i}" in directions else str(i)
                if key in directions:
                    gate._gate_offset_dirs_p[p][slot_idx].copy_(
                        directions[key].float().to(gate._gate_offset_dirs_p.device)
                    )
                    alpha = float(per_layer_alphas.get(str(i), global_alpha))
                    gate._gate_offset_alphas_p[p][slot_idx] = alpha

        n_active = min(len(new_dirs), MAX_DIRS)
        if n_active < MAX_DIRS:
            for i in target_layers:
                if i >= len(layers):
                    continue
                gate = getattr(getattr(layers[i], "mlp", None), "gate", None)
                if gate is not None and hasattr(gate, "_gate_offset_alphas_p"):
                    gate._gate_offset_alphas_p[p][n_active:].zero_()

        changes.append(f"gate_offset[{p}] dirs reloaded: {', '.join(labels)}")
        _recompute_gate_composites(layers, target_layers, profile_idx=p)

    elif alphas_changed:
        labels = []
        for slot_idx, entry in enumerate(new_dirs[:MAX_DIRS]):
            global_alpha = float(entry.get("alpha", 0.0))
            per_layer_alphas = entry.get("alpha_per_layer", {})
            label = entry.get("label", f"slot_{slot_idx}")
            labels.append(f"{label}={'per-layer' if per_layer_alphas else f'{global_alpha:.2f}'}")

            for i in target_layers:
                if i >= len(layers):
                    continue
                gate = getattr(getattr(layers[i], "mlp", None), "gate", None)
                if gate is not None and hasattr(gate, "_gate_offset_alphas_p"):
                    alpha = float(per_layer_alphas.get(str(i), global_alpha))
                    gate._gate_offset_alphas_p[p][slot_idx] = alpha

        changes.append(f"gate_offset[{p}] alphas: {', '.join(labels)}")
        _recompute_gate_composites(layers, target_layers, profile_idx=p)


def _apply_logit_floor_config(
    new_cfg: dict[str, Any],
    old_cfg: dict[str, Any],
    changes: list[str],
    *,
    profile_idx: int = 0,
) -> None:
    """Update logit floor buffers from config."""
    new_lf = new_cfg.get("logit_floor", {})
    old_lf = old_cfg.get("logit_floor", {})

    model_inner = getattr(_model, "model", _model)
    layers = list(model_inner.layers)
    target_layers = resolve_target_layers(new_cfg, section_key="logit_floor")
    old_target_layers = resolve_target_layers(old_cfg, section_key="logit_floor", warn=False)
    p = profile_idx

    removed_layers = old_target_layers - target_layers
    if removed_layers:
        for i in removed_layers:
            if i >= len(layers):
                continue
            gate = getattr(getattr(layers[i], "mlp", None), "gate", None)
            if gate is not None and hasattr(gate, "_logit_floor_p"):
                gate._logit_floor_p[p].fill_(float("-inf"))
        changes.append(f"logit_floor[{p}]: removed layers {sorted(removed_layers)} (reset to -inf)")

    lf_enabled = new_lf.get("enabled", False)
    was_enabled = old_lf.get("enabled", False)

    if was_enabled and not lf_enabled:
        for i in target_layers:
            if i >= len(layers):
                continue
            gate = getattr(getattr(layers[i], "mlp", None), "gate", None)
            if gate is not None and hasattr(gate, "_logit_floor_p"):
                gate._logit_floor_p[p].fill_(float("-inf"))
        changes.append(f"logit_floor[{p}]: disabled (reset to -inf)")
        return

    new_path = new_lf.get("floor_values_path", "")
    old_path = old_lf.get("floor_values_path", "")

    if lf_enabled and (new_path != old_path or (not was_enabled and lf_enabled)):
        if new_path and Path(new_path).exists():
            floors = torch.load(new_path, weights_only=True, map_location="cpu")
            for i in target_layers:
                if i >= len(layers):
                    continue
                gate = getattr(getattr(layers[i], "mlp", None), "gate", None)
                if gate is None or not hasattr(gate, "_logit_floor_p"):
                    continue
                key = f"layer_{i}" if f"layer_{i}" in floors else str(i)
                if key in floors:
                    gate._logit_floor_p[p].copy_(
                        floors[key].float().to(gate._logit_floor_p.device)
                    )
            changes.append(f"logit_floor[{p}]: loaded from {new_path}")
        elif lf_enabled and not new_path:
            changes.append(f"logit_floor[{p}]: enabled but no floor_values_path specified")


def _apply_residual_direction_config(
    new_cfg: dict[str, Any],
    old_cfg: dict[str, Any],
    changes: list[str],
    *,
    profile_idx: int = 0,
) -> None:
    """Update multi-direction residual buffers from config."""
    new_rd = new_cfg.get("residual_direction", {})
    old_rd = old_cfg.get("residual_direction", {})

    model_inner = getattr(_model, "model", _model)
    layers = list(model_inner.layers)
    target_layers = resolve_target_layers(new_cfg, section_key="residual_direction")
    old_target_layers = resolve_target_layers(old_cfg, section_key="residual_direction", warn=False)
    p = profile_idx

    removed_layers = old_target_layers - target_layers
    if removed_layers:
        for i in removed_layers:
            if i >= len(layers):
                continue
            layer = layers[i]
            if hasattr(layer, "_residual_alphas_p"):
                layer._residual_alphas_p[p].zero_()
        changes.append(f"residual_dir[{p}]: removed layers {sorted(removed_layers)} (alphas zeroed)")

    rd_enabled = new_rd.get("enabled", False)
    was_enabled = old_rd.get("enabled", False)

    if was_enabled and not rd_enabled:
        for i in target_layers:
            if i >= len(layers):
                continue
            layer = layers[i]
            if hasattr(layer, "_residual_alphas_p"):
                layer._residual_alphas_p[p].zero_()
        changes.append(f"residual_dir[{p}]: disabled (alphas zeroed)")
        return

    if not rd_enabled:
        return

    new_dirs = _normalize_directions_config(new_rd)
    old_dirs = _normalize_directions_config(old_rd)

    just_enabled = not was_enabled and rd_enabled
    dirs_changed = just_enabled or _directions_changed(new_dirs, old_dirs)
    alphas_changed = _alphas_changed(new_dirs, old_dirs)

    if dirs_changed:
        for i in target_layers:
            if i >= len(layers):
                continue
            layer = layers[i]
            if not hasattr(layer, "_residual_dirs_p"):
                continue
            layer._residual_dirs_p[p].zero_()
            layer._residual_alphas_p[p].zero_()

        labels = []
        for slot_idx, entry in enumerate(new_dirs[:MAX_DIRS]):
            path = entry.get("path", "")
            global_alpha = float(entry.get("alpha", 0.0))
            per_layer_alphas = entry.get("alpha_per_layer", {})
            label = entry.get("label", f"slot_{slot_idx}")
            labels.append(f"{label}={'per-layer' if per_layer_alphas else f'{global_alpha:.2f}'}")
            if not path or not Path(path).exists():
                continue
            directions = torch.load(path, weights_only=True, map_location="cpu")
            stacked = None
            if isinstance(directions, dict) and "direction" in directions:
                v = directions["direction"]
                if isinstance(v, torch.Tensor) and v.dim() == 2:
                    stacked = v
            for i in target_layers:
                if i >= len(layers):
                    continue
                layer = layers[i]
                if not hasattr(layer, "_residual_dirs_p"):
                    continue
                d = None
                if stacked is not None and i < stacked.shape[0]:
                    d = stacked[i].float()
                else:
                    key = f"layer_{i}" if f"layer_{i}" in directions else str(i)
                    if key in directions:
                        d = directions[key].float()
                if d is not None:
                    d = d / (d.norm() + 1e-8)
                    layer._residual_dirs_p[p][slot_idx].copy_(
                        d.to(layer._residual_dirs_p.device)
                    )
                    alpha = float(per_layer_alphas.get(str(i), global_alpha))
                    layer._residual_alphas_p[p][slot_idx] = alpha

        n_active = min(len(new_dirs), MAX_DIRS)
        if n_active < MAX_DIRS:
            for i in target_layers:
                if i >= len(layers):
                    continue
                layer = layers[i]
                if hasattr(layer, "_residual_alphas_p"):
                    layer._residual_alphas_p[p][n_active:].zero_()

        changes.append(f"residual_dir[{p}] reloaded: {', '.join(labels)}")

    elif alphas_changed:
        labels = []
        for slot_idx, entry in enumerate(new_dirs[:MAX_DIRS]):
            global_alpha = float(entry.get("alpha", 0.0))
            per_layer_alphas = entry.get("alpha_per_layer", {})
            label = entry.get("label", f"slot_{slot_idx}")
            labels.append(f"{label}={'per-layer' if per_layer_alphas else f'{global_alpha:.2f}'}")

            for i in target_layers:
                if i >= len(layers):
                    continue
                layer = layers[i]
                if hasattr(layer, "_residual_alphas_p"):
                    alpha = float(per_layer_alphas.get(str(i), global_alpha))
                    layer._residual_alphas_p[p][slot_idx] = alpha

        changes.append(f"residual_dir[{p}] alphas: {', '.join(labels)}")


def _apply_shared_expert_config(
    new_cfg: dict[str, Any],
    old_cfg: dict[str, Any],
    changes: list[str],
    *,
    profile_idx: int = 0,
) -> None:
    """Update shared expert intervention buffers from config."""
    new_se = new_cfg.get("shared_expert_intervention", {})
    old_se = old_cfg.get("shared_expert_intervention", {})

    model_inner = getattr(_model, "model", _model)
    layers = list(model_inner.layers)
    target_layers = resolve_target_layers(new_cfg, section_key="shared_expert_intervention")
    old_target_layers = resolve_target_layers(old_cfg, section_key="shared_expert_intervention", warn=False)
    p = profile_idx

    removed_layers = old_target_layers - target_layers
    if removed_layers:
        for i in removed_layers:
            if i >= len(layers):
                continue
            moe = getattr(layers[i], "mlp", None)
            if moe is not None and hasattr(moe, "_shared_expert_alpha_p"):
                moe._shared_expert_alpha_p[p] = 0.0
        changes.append(f"shared_expert[{p}]: removed layers {sorted(removed_layers)} (alpha zeroed)")

    se_enabled = new_se.get("enabled", False)
    was_enabled = old_se.get("enabled", False)

    if was_enabled and not se_enabled:
        for i in target_layers:
            if i >= len(layers):
                continue
            moe = getattr(layers[i], "mlp", None)
            if moe is not None and hasattr(moe, "_shared_expert_alpha_p"):
                moe._shared_expert_alpha_p[p] = 0.0
        changes.append(f"shared_expert[{p}]: disabled (alpha zeroed)")
        return

    if not se_enabled:
        return

    new_path = new_se.get("direction_path", "")
    old_path = old_se.get("direction_path", "")
    new_alpha = float(new_se.get("alpha", 0.0))
    old_alpha = float(old_se.get("alpha", 0.0))
    new_pla = new_se.get("alpha_per_layer", {})
    old_pla = old_se.get("alpha_per_layer", {})

    just_enabled = not was_enabled and se_enabled
    path_changed = just_enabled or new_path != old_path

    if path_changed:
        if new_path and Path(new_path).exists():
            directions = torch.load(new_path, weights_only=True, map_location="cpu")
            for i in target_layers:
                if i >= len(layers):
                    continue
                moe = getattr(layers[i], "mlp", None)
                if moe is None or not hasattr(moe, "_shared_expert_direction_p"):
                    continue
                key = f"layer_{i}" if f"layer_{i}" in directions else str(i)
                if key in directions:
                    d = directions[key].float()
                    d = d / (d.norm() + 1e-8)
                    moe._shared_expert_direction_p[p].copy_(
                        d.to(moe._shared_expert_direction_p.device)
                    )
                    alpha = float(new_pla.get(str(i), new_alpha))
                    moe._shared_expert_alpha_p[p] = alpha
            label = "per-layer" if new_pla else f"{new_alpha:.3f}"
            changes.append(f"shared_expert[{p}]: direction reloaded, alpha={label}")
        else:
            changes.append(f"shared_expert[{p}]: enabled but path not found ({new_path})")

    elif new_alpha != old_alpha or new_pla != old_pla:
        for i in target_layers:
            if i >= len(layers):
                continue
            moe = getattr(layers[i], "mlp", None)
            if moe is not None and hasattr(moe, "_shared_expert_alpha_p"):
                alpha = float(new_pla.get(str(i), new_alpha))
                moe._shared_expert_alpha_p[p] = alpha
        label = "per-layer" if new_pla else f"{new_alpha:.3f}"
        changes.append(f"shared_expert[{p}]: alpha={label}")


def _apply_pre_attn_config(
    new_cfg: dict[str, Any],
    old_cfg: dict[str, Any],
    changes: list[str],
    *,
    profile_idx: int = 0,
    agreed: tuple[bool, Any] | None = None,
) -> None:
    """Update pre-attention intervention buffers from config."""
    new_pa = new_cfg.get("pre_attn_intervention", {})
    old_pa = old_cfg.get("pre_attn_intervention", {})

    model_inner = getattr(_model, "model", _model)
    layers = list(model_inner.layers)
    p = profile_idx
    if any(hasattr(lyr, "_pre_attn_dirs_p") for lyr in layers):
        _apply_pre_attn_multi_config(layers, new_pa, old_pa, new_cfg, changes, profile_idx=p, agreed=agreed)
        return
    if isinstance(new_pa, dict) and "directions" in new_pa:
        _refuse_pre_attn(layers, changes, p, "directions needs a server started with max_directions > 1")
        return
    target_layers = resolve_target_layers(new_cfg, section_key="pre_attn_intervention")
    old_target_layers = resolve_target_layers(old_cfg, section_key="pre_attn_intervention", warn=False)

    removed_layers = old_target_layers - target_layers
    if removed_layers:
        for i in removed_layers:
            if i >= len(layers):
                continue
            layer = layers[i]
            if hasattr(layer, "_pre_attn_alpha_p"):
                layer._pre_attn_alpha_p[p] = 0.0
        changes.append(f"pre_attn[{p}]: removed layers {sorted(removed_layers)} (alpha zeroed)")

    pa_enabled = new_pa.get("enabled", False)
    was_enabled = old_pa.get("enabled", False)

    if was_enabled and not pa_enabled:
        for i in target_layers:
            if i >= len(layers):
                continue
            layer = layers[i]
            if hasattr(layer, "_pre_attn_alpha_p"):
                layer._pre_attn_alpha_p[p] = 0.0
        changes.append(f"pre_attn[{p}]: disabled (alpha zeroed)")
        return

    if not pa_enabled:
        return

    new_path = new_pa.get("direction_path", "")
    old_path = old_pa.get("direction_path", "")
    new_alpha_raw = new_pa.get("alpha", 0.0)
    old_alpha_raw = old_pa.get("alpha", 0.0)
    new_alpha = 0.0 if isinstance(new_alpha_raw, str) else float(new_alpha_raw)
    old_alpha = 0.0 if isinstance(old_alpha_raw, str) else float(old_alpha_raw)
    new_pla = new_pa.get("alpha_per_layer", {})
    old_pla = old_pa.get("alpha_per_layer", {})

    just_enabled = not was_enabled and pa_enabled
    path_changed = just_enabled or new_path != old_path

    if path_changed:
        if not new_path or not Path(new_path).exists():
            _refuse_pre_attn(layers, changes, p, f"direction_path not found ({new_path})")
            return
        directions = torch.load(new_path, weights_only=True, map_location="cpu")
        stacked = None
        if isinstance(directions, torch.Tensor) and directions.dim() == 2:
            stacked = directions
        elif isinstance(directions, dict) and "direction" in directions:
            v = directions["direction"]
            if isinstance(v, torch.Tensor) and v.dim() == 2:
                stacked = v
        vecs = {}
        for i in target_layers:
            if i >= len(layers) or not hasattr(layers[i], "_pre_attn_direction_p"):
                continue
            d = None
            if stacked is not None and i < stacked.shape[0]:
                d = stacked[i].float()
            elif isinstance(directions, dict):
                key = f"layer_{i}" if f"layer_{i}" in directions else str(i)
                if key in directions:
                    d = directions[key].float()
            vecs[i] = d
        missing = sorted(i for i, d in vecs.items() if d is None)
        if missing:
            # BUG-225: a target layer without a vector would keep its old direction and alpha (stale).
            _refuse_pre_attn(layers, changes, p, f"{new_path} has no vector for target layers {missing}")
            return
        for i, d in vecs.items():
            layer = layers[i]
            d = d / (d.norm() + 1e-8)
            layer._pre_attn_direction_p[p].copy_(d.to(layer._pre_attn_direction_p.device))
            layer._pre_attn_alpha_p[p] = float(new_pla.get(str(i), new_alpha))
        label = "per-layer" if new_pla else f"{new_alpha:.3f}"
        changes.append(f"pre_attn[{p}]: direction reloaded, alpha={label}")

    elif new_alpha != old_alpha or new_pla != old_pla:
        for i in target_layers:
            if i >= len(layers):
                continue
            layer = layers[i]
            if hasattr(layer, "_pre_attn_alpha_p"):
                alpha = float(new_pla.get(str(i), new_alpha))
                layer._pre_attn_alpha_p[p] = alpha
        label = "per-layer" if new_pla else f"{new_alpha:.3f}"
        changes.append(f"pre_attn[{p}]: alpha={label}")


def _refuse_pre_attn(layers: list, changes: list[str], p: int, why: str) -> None:
    """Fail closed: this profile's pre_attn alphas go to 0, with a loud, grep-able error line."""
    for lyr in layers:
        if hasattr(lyr, "_pre_attn_alphas_p"):
            lyr._pre_attn_alphas_p[p].zero_()
        if hasattr(lyr, "_pre_attn_alpha_p"):
            lyr._pre_attn_alpha_p[p] = 0.0
    logger.error("[intervention] REFUSED pre_attn config for profile %d (alphas zeroed): %s", p, why)
    changes.append(f"pre_attn[{p}]: REFUSED ({why}); alphas zeroed")


def _apply_pre_attn_multi_config(layers, new_pa, old_pa, new_cfg, changes, *, profile_idx: int,
                                 agreed: tuple[bool, Any] | None = None) -> None:
    """Rank-k path: every reload re-derives this profile's buffers in place from the full config (target
    layers can change without the section changing); direction files are cached by path, mtime and size."""
    from sglang.srt.capture import pre_attn_multi

    if agreed is not None:
        ok, payload = agreed
        if not ok:
            _refuse_pre_attn(layers, changes, profile_idx, payload)
            return
        n = pre_attn_multi.write(layers, payload, profile_idx)
        changes.append(f"pre_attn[{profile_idx}]: rank-k reloaded on {n} layers")
        return

    if isinstance(new_pa, dict) and "max_directions" in new_pa \
            and new_pa["max_directions"] != layers[0]._pre_attn_dirs_p.shape[1]:
        _refuse_pre_attn(layers, changes, profile_idx,
                         f"max_directions {new_pa['max_directions']} != startup {layers[0]._pre_attn_dirs_p.shape[1]}")
        return
    try:
        n = pre_attn_multi.apply(layers, new_cfg, profile_idx)
    except CaptureConfigError as e:
        _refuse_pre_attn(layers, changes, profile_idx, str(e))
        return
    changes.append(f"pre_attn[{profile_idx}]: rank-k reloaded on {n} layers")


def _apply_post_layer_config(
    new_cfg: dict[str, Any],
    old_cfg: dict[str, Any],
    changes: list[str],
    *,
    profile_idx: int = 0,
) -> None:
    """Update multi-direction post-layer intervention buffers from config."""
    new_pl = new_cfg.get("post_layer_intervention", {})
    old_pl = old_cfg.get("post_layer_intervention", {})

    model_inner = getattr(_model, "model", _model)
    layers = list(model_inner.layers)
    target_layers = resolve_target_layers(new_cfg, section_key="post_layer_intervention")
    old_target_layers = resolve_target_layers(old_cfg, section_key="post_layer_intervention", warn=False)
    p = profile_idx

    removed_layers = old_target_layers - target_layers
    if removed_layers:
        for i in removed_layers:
            if i >= len(layers):
                continue
            layer = layers[i]
            if hasattr(layer, "_post_layer_alphas_p"):
                layer._post_layer_alphas_p[p].zero_()
        changes.append(f"post_layer[{p}]: removed layers {sorted(removed_layers)} (alphas zeroed)")

    pl_enabled = new_pl.get("enabled", False)
    was_enabled = old_pl.get("enabled", False)

    if was_enabled and not pl_enabled:
        for i in target_layers:
            if i >= len(layers):
                continue
            layer = layers[i]
            if hasattr(layer, "_post_layer_alphas_p"):
                layer._post_layer_alphas_p[p].zero_()
        changes.append(f"post_layer[{p}]: disabled (alphas zeroed)")
        return

    if not pl_enabled:
        return

    new_dirs = _normalize_directions_config(new_pl)
    old_dirs = _normalize_directions_config(old_pl)

    just_enabled = not was_enabled and pl_enabled
    dirs_changed = just_enabled or _directions_changed(new_dirs, old_dirs)
    alphas_changed = _alphas_changed(new_dirs, old_dirs)

    if dirs_changed:
        for i in target_layers:
            if i >= len(layers):
                continue
            layer = layers[i]
            if not hasattr(layer, "_post_layer_dirs_p"):
                continue
            layer._post_layer_dirs_p[p].zero_()
            layer._post_layer_alphas_p[p].zero_()

        labels = []
        for slot_idx, entry in enumerate(new_dirs[:MAX_DIRS]):
            path = entry.get("path", "")
            global_alpha = float(entry.get("alpha", 0.0))
            per_layer_alphas = entry.get("alpha_per_layer", {})
            label = entry.get("label", f"slot_{slot_idx}")
            labels.append(f"{label}={'per-layer' if per_layer_alphas else f'{global_alpha:.2f}'}")
            if not path or not Path(path).exists():
                continue
            directions = torch.load(path, weights_only=True, map_location="cpu")
            stacked = None
            if isinstance(directions, dict) and "direction" in directions:
                v = directions["direction"]
                if isinstance(v, torch.Tensor) and v.dim() == 2:
                    stacked = v
            for i in target_layers:
                if i >= len(layers):
                    continue
                layer = layers[i]
                if not hasattr(layer, "_post_layer_dirs_p"):
                    continue
                d = None
                if stacked is not None and i < stacked.shape[0]:
                    d = stacked[i].float()
                else:
                    key = f"layer_{i}" if f"layer_{i}" in directions else str(i)
                    if key in directions:
                        d = directions[key].float()
                if d is not None:
                    d = d / (d.norm() + 1e-8)
                    layer._post_layer_dirs_p[p][slot_idx].copy_(
                        d.to(layer._post_layer_dirs_p.device)
                    )
                    alpha = float(per_layer_alphas.get(str(i), global_alpha))
                    layer._post_layer_alphas_p[p][slot_idx] = alpha

        n_active = min(len(new_dirs), MAX_DIRS)
        if n_active < MAX_DIRS:
            for i in target_layers:
                if i >= len(layers):
                    continue
                layer = layers[i]
                if hasattr(layer, "_post_layer_alphas_p"):
                    layer._post_layer_alphas_p[p][n_active:].zero_()

        changes.append(f"post_layer[{p}] reloaded: {', '.join(labels)}")

    elif alphas_changed:
        labels = []
        for slot_idx, entry in enumerate(new_dirs[:MAX_DIRS]):
            global_alpha = float(entry.get("alpha", 0.0))
            per_layer_alphas = entry.get("alpha_per_layer", {})
            label = entry.get("label", f"slot_{slot_idx}")
            labels.append(f"{label}={'per-layer' if per_layer_alphas else f'{global_alpha:.2f}'}")

            for i in target_layers:
                if i >= len(layers):
                    continue
                layer = layers[i]
                if hasattr(layer, "_post_layer_alphas_p"):
                    alpha = float(per_layer_alphas.get(str(i), global_alpha))
                    layer._post_layer_alphas_p[p][slot_idx] = alpha

        changes.append(f"post_layer[{p}] alphas: {', '.join(labels)}")


def _recompute_gate_composites(
    layers: list, target_layers: set[int], *, profile_idx: int = 0,
) -> None:
    """Recompute composite = alphas @ dirs for a specific profile's target layers."""
    p = profile_idx
    for i in target_layers:
        if i >= len(layers):
            continue
        gate = getattr(getattr(layers[i], "mlp", None), "gate", None)
        if gate is None or not hasattr(gate, "_gate_offset_composite_p"):
            continue
        composite = gate._gate_offset_alphas_p[p] @ gate._gate_offset_dirs_p[p]
        gate._gate_offset_composite_p[p].copy_(composite)


def _directions_changed(new_dirs: list[dict], old_dirs: list[dict]) -> bool:
    """Check if direction paths or count changed (requires full reload)."""
    if len(new_dirs) != len(old_dirs):
        return True
    for new, old in zip(new_dirs, old_dirs):
        if new.get("path", "") != old.get("path", ""):
            return True
    return False


def _alphas_changed(new_dirs: list[dict], old_dirs: list[dict]) -> bool:
    """Check if any alpha values changed (paths same, alphas different)."""
    if len(new_dirs) != len(old_dirs):
        return False
    for new, old in zip(new_dirs, old_dirs):
        if float(new.get("alpha", 0.0)) != float(old.get("alpha", 0.0)):
            return True
        new_pla = new.get("alpha_per_layer", {})
        old_pla = old.get("alpha_per_layer", {})
        if set(new_pla.keys()) != set(old_pla.keys()):
            return True
        for k in new_pla:
            if float(new_pla[k]) != float(old_pla.get(k, 0.0)):
                return True
    return False


def _zero_direction_tables() -> None:
    """Startup sync only: also zero the direction tables (alphas alone already make them inert), so that after the
    agreed re-derive every rank's tables are bit-identical, including sections the agreed config leaves disabled."""
    model_inner = getattr(_model, "model", _model)
    for layer in model_inner.layers:
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        moe = getattr(layer, "mlp", None)
        for owner, name in ((gate, "_gate_offset_dirs_p"), (layer, "_residual_dirs_p"), (layer, "_post_layer_dirs_p"),
                            (moe, "_shared_expert_direction_p"), (layer, "_pre_attn_direction_p"),
                            (layer, "_pre_attn_dirs_p")):
            if owner is not None and hasattr(owner, name):
                getattr(owner, name).zero_()


def _zero_all_buffers(changes: list[str]) -> None:
    """Reset all intervention buffers to no-op values (intervention disabled).

    Layer-level alphas (pre_attn, residual, shared expert, post_layer) are reset on EVERY layer; only the
    router buffers need a MoE gate. Dense layers (e.g. GLM-5.3 layers 0-2) have no gate (BUG-224).
    """
    model_inner = getattr(_model, "model", _model)
    layers = list(model_inner.layers)

    zeroed = 0
    pre_attn = 0
    for layer in layers:
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is not None:
            if hasattr(gate, "_gate_offset_alphas_p"):
                gate._gate_offset_alphas_p.zero_()
                zeroed += 1
            if hasattr(gate, "_gate_offset_composite_p"):
                gate._gate_offset_composite_p.zero_()
            if hasattr(gate, "_logit_floor_p"):
                gate._logit_floor_p.fill_(float("-inf"))
        if hasattr(layer, "_residual_alphas_p"):
            layer._residual_alphas_p.zero_()
        moe = getattr(layer, "mlp", None)
        if moe is not None and hasattr(moe, "_shared_expert_alpha_p"):
            moe._shared_expert_alpha_p.zero_()
        if hasattr(layer, "_pre_attn_alpha_p"):
            layer._pre_attn_alpha_p.zero_()
            pre_attn += 1
        if hasattr(layer, "_pre_attn_alphas_p"):
            layer._pre_attn_alphas_p.zero_()
        if hasattr(layer, "_post_layer_alphas_p"):
            layer._post_layer_alphas_p.zero_()

    if zeroed > 0 or pre_attn > 0:
        changes.append(f"all buffers zeroed ({zeroed} gate layers, {pre_attn} pre_attn layers)")

"""Capture and intervention config schema, defaults, and validation.

Provides:
  - Default config dicts for capture_control.json and intervention_control.json
  - Deprecation mapping from legacy keys to current names (with warnings)
  - Startup validation: direction_path must exist when intervention enabled,
    alpha=0 means "disabled slot" not "enabled but doing nothing"

Config is loaded from JSON files on disk (not pydantic, not CLI args).
This module normalizes and validates after JSON parse.
"""

from __future__ import annotations

import hashlib
import logging
import os
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# --- Control file locations (per-server override via env) ---

DEFAULT_CAPTURE_CONTROL_PATH = Path("/tmp/capture_control.json")
DEFAULT_INTERVENTION_CONTROL_PATH = Path("/tmp/intervention_control.json")
CAPTURE_CONTROL_ENV = "SGLANG_CAPTURE_CONTROL_PATH"
INTERVENTION_CONTROL_ENV = "SGLANG_INTERVENTION_CONTROL_PATH"


def capture_control_path() -> Path:
    return Path(os.environ.get(CAPTURE_CONTROL_ENV) or DEFAULT_CAPTURE_CONTROL_PATH)


def intervention_control_path() -> Path:
    return Path(os.environ.get(INTERVENTION_CONTROL_ENV) or DEFAULT_INTERVENTION_CONTROL_PATH)


# Reserved radix-namespace markers appended by intervention_extra_key (BUG-227).
INTERVENTION_KEY_MARKERS = (":ipx", ":icv")


def extra_key_has_reserved_marker(extra_key: str | None) -> bool:
    return extra_key is not None and any(m in extra_key for m in INTERVENTION_KEY_MARKERS)


def intervention_extra_key(extra_key: str | None, *, profile_idx: int, config_version: str) -> str | None:
    """Radix-cache namespace for a request's intervention state.

    Profiles never share prompt KV (``:ipx``), and neither do two versions of the
    control file (``:icv``, BUG-144), since pre-attention interventions change K/V.
    A caller key containing a reserved marker is refused at the API (TokenizerManager); one
    that still arrives here is neutralized (":" -> ";") so it can never equal another
    profile's or config version's namespace (BUG-227).
    """
    if extra_key_has_reserved_marker(extra_key):
        extra_key = extra_key.replace(":", ";")
    if profile_idx != 0:
        extra_key = (extra_key or "") + f":ipx{profile_idx}"
    if config_version:
        extra_key = (extra_key or "") + f":icv{config_version}"
    return extra_key


_icv_cache: tuple[tuple[str, int, int], str] | None = None


def intervention_config_version() -> str:
    """Content hash (16 hex) of the intervention control file; "" when absent.

    Stamped once per request in the tokenizer process so every TP rank keys the radix
    cache identically (BUG-144); re-hashed only when the file's mtime or size changes.
    """
    global _icv_cache
    path = intervention_control_path()
    try:
        st = path.stat()
    except OSError:
        return ""
    key = (str(path), st.st_mtime_ns, st.st_size)
    if _icv_cache is not None and _icv_cache[0] == key:
        return _icv_cache[1]
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    version = hashlib.sha256(data).hexdigest()[:16]
    _icv_cache = (key, version)
    return version


# --- Deprecation mapping: old key -> new key ---

_CAPTURE_KEY_RENAMES: dict[str, str] = {
    "capture_gate_logits_deprecated": "capture_gate_logits",
    "capture_layer_output_deprecated": "capture_layer_output",
    "e2b_capture": "capture_pre_moe",
    "capture_mla_latent_deprecated": "capture_mla_latent",
    "capture_head_norms_deprecated": "capture_head_norms",
    "capture_logit_attr_deprecated": "capture_logit_attr",
    "e6_capture": "capture_pre_attn",
}

_INTERVENTION_KEY_RENAMES: dict[str, str] = {
    "strategy_a": "logit_floor",
    "strategy_b": "gate_offset",
    "strategy_c": "residual_direction",
    "strategy_d": "pre_attn_intervention",
    "strategy_e": "pre_attn_intervention",
}

# --- Capture defaults ---

CAPTURE_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "max_prefill_tokens": 8192,
    "max_batch_size": 256,
    "max_slots": 256,
    "parallel_capture": False,
    "residual_stream_layers": [21, 23, 55, 57, 59, 60],
    "head_probe_layers": [],
    "head_stream_layers": [],
    "dla_target_tokens": [],
    "capture_routing": True,
    "capture_residual": True,
    "capture_mla_latent": True,
    "capture_pre_moe": False,
    "capture_pre_attn": False,
    "capture_expert_selection": False,
    "output_dir": "/tmp/instrument_data",
}

# --- Intervention defaults ---

INTERVENTION_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "max_batch_size": 256,
    "gate_offset": {
        "enabled": True,
        "directions": [],
    },
    "logit_floor": {
        "enabled": False,
        "floor_values_path": None,
    },
    "residual_direction": {
        "enabled": False,
        "directions": [],
    },
    "shared_expert_intervention": {
        "enabled": False,
        "direction_path": None,
        "alpha": 0.0,
    },
    "pre_attn_intervention": {
        "enabled": False,
        "direction_path": None,
        "alpha": 0.0,
    },
    "post_layer_intervention": {
        "enabled": False,
        "directions": [],
    },
}


class CaptureConfigError(ValueError):
    """Raised at startup for invalid capture/intervention configuration."""

    pass


def apply_capture_defaults(cfg: dict[str, Any]) -> dict[str, Any]:
    """Apply defaults and deprecation mapping to a raw capture config dict.

    Mutates and returns cfg. Logs deprecation warnings for renamed keys.
    """
    cfg = _apply_deprecation_renames(cfg, _CAPTURE_KEY_RENAMES, "capture")
    for key, default in CAPTURE_DEFAULTS.items():
        cfg.setdefault(key, default)
    return cfg


def apply_intervention_defaults(cfg: dict[str, Any]) -> dict[str, Any]:
    """Apply defaults and deprecation mapping to a raw intervention config dict.

    Mutates and returns cfg. Logs deprecation warnings for renamed keys.
    """
    cfg = _apply_deprecation_renames(cfg, _INTERVENTION_KEY_RENAMES, "intervention")
    for key, default in INTERVENTION_DEFAULTS.items():
        if key not in cfg:
            cfg[key] = default
        elif isinstance(default, dict) and isinstance(cfg[key], dict):
            for sub_key, sub_default in default.items():
                cfg[key].setdefault(sub_key, sub_default)
    return cfg


def validate_capture_config(cfg: dict[str, Any]) -> None:
    """Validate capture config at startup. Raises CaptureConfigError on failure."""
    if not cfg.get("enabled", False):
        return

    max_prefill = cfg.get("max_prefill_tokens", 8192)
    if not isinstance(max_prefill, int) or max_prefill <= 0:
        raise CaptureConfigError(
            f"max_prefill_tokens must be a positive integer, got: {max_prefill}"
        )

    max_bs = cfg.get("max_batch_size", 256)
    if not isinstance(max_bs, int) or max_bs <= 0:
        raise CaptureConfigError(
            f"max_batch_size must be a positive integer, got: {max_bs}"
        )

    output_dir = cfg.get("output_dir", "/tmp/instrument_data")
    output_path = Path(output_dir)
    if output_path.exists() and not output_path.is_dir():
        raise CaptureConfigError(
            f"output_dir exists but is not a directory: {output_dir}"
        )


class InterventionRuntimeError(CaptureConfigError):
    """Server settings under which interventions would not apply to every forward; fatal at startup."""


_GCI_ENV = "SGLANG_ENABLE_INTERVENTION_GRAPHS"


def validate_intervention_runtime(
    *,
    prefill_graph_backend: str | None,
    decoder_tail_graph_active: bool = False,
    graph_mode: bool = False,
    speculative_algorithm: Any = None,
    attn_dp_size: int = 1,
    disaggregation_mode: Any = "null",
    two_batch_overlap: bool = False,
) -> None:
    """Refuse server settings under which interventions would not apply to every forward.

    Without graph mode, interventions require eager prefill: the hooks would select the
    profile with a host int that a captured graph bakes in. Graph mode allows prefill graphs,
    but not settings the shared scratch and device-side profile do not cover. The DeepSeek-V4
    replay tail is refused in every mode (graph mode is not validated inside it).
    """
    # DeepSeek-V4 replay-tail graphs capture the late layers mid-serving, outside the prefill backend (BUG-182).
    if decoder_tail_graph_active:
        raise InterventionRuntimeError(
            "[intervention] DeepSeek-V4 decoder replay-tail CUDA graphs are active "
            "(SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS > 0); interventions cannot run inside them. "
            "Launch with SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=0."
        )
    if not graph_mode:
        _refuse_prefill_graphs_without_graph_mode(prefill_graph_backend=prefill_graph_backend)
        return
    errors = _graph_mode_conflicts(
        speculative_algorithm=speculative_algorithm,
        attn_dp_size=attn_dp_size,
        disaggregation_mode=disaggregation_mode,
        two_batch_overlap=two_batch_overlap,
    )
    if errors:
        raise InterventionRuntimeError(
            f"[intervention] graph mode ({_GCI_ENV}=1) is incompatible with: " + " | ".join(errors)
        )


def _refuse_prefill_graphs_without_graph_mode(*, prefill_graph_backend: str | None) -> None:
    if prefill_graph_backend not in (None, "disabled"):
        raise InterventionRuntimeError(
            f"[intervention] prefill CUDA graph backend is '{prefill_graph_backend}'; interventions "
            "require eager prefill. Launch with --cuda-graph-backend-prefill disabled "
            f"(decode graphs stay on), or enable graph-compatible interventions with {_GCI_ENV}=1."
        )


def _graph_mode_conflicts(
    *, speculative_algorithm: Any, attn_dp_size: int, disaggregation_mode: Any, two_batch_overlap: bool
) -> list[str]:
    errors: list[str] = []
    # Draft and verify forwards run their own graphs and call the model outside _forward_raw.
    spec = speculative_algorithm.name if isinstance(speculative_algorithm, Enum) else speculative_algorithm
    # Upstream spells "off" as None or "NONE".
    if spec is not None and str(spec).upper() != "NONE":
        errors.append(f"speculative decoding ({spec})")
    # Ranks would replay buckets sized by other ranks' rows; the scratch is sized per rank.
    if attn_dp_size > 1:
        errors.append(f"DP attention (attn_dp_size={attn_dp_size})")
    mode = disaggregation_mode.value if isinstance(disaggregation_mode, Enum) else disaggregation_mode
    if mode not in (None, "null"):
        errors.append(f"PD disaggregation (mode={mode})")
    # Two interleaved micro-batches would share one scratch set.
    if two_batch_overlap:
        errors.append("two-batch overlap")
    return errors


class InterventionInitError(CaptureConfigError):
    """Intervention init failed while a control config is present; fatal at startup (BUG-180)."""


def raise_if_intervention_configured(exc: BaseException, control_path: Path | None = None) -> None:
    """Abort startup on an intervention-init failure while a control config is present (BUG-180).

    With no control file there is nothing to apply, so the caller may log and continue.
    ``control_path`` must resolve to the file register_intervention_buffers reads.
    """
    if isinstance(exc, InterventionRuntimeError):
        raise exc
    if control_path is None:
        control_path = intervention_control_path()
    if control_path.exists():
        raise InterventionInitError(
            f"[intervention] init failed with control config {control_path} present; refusing to "
            f"serve with interventions off. Fix or remove the config. Cause: {type(exc).__name__}: {exc}"
        ) from exc


def validate_intervention_config(cfg: dict[str, Any]) -> None:
    """Validate intervention config at startup. Raises CaptureConfigError on failure.

    Key rules:
    - direction_path must exist on disk when the intervention is enabled
    - alpha=0 is allowed (algebraic no-op) but logs a warning if enabled=True
    """
    if not cfg.get("enabled", False):
        return

    layers = cfg.get("layers", [])
    if not isinstance(layers, list) or not all(isinstance(x, int) for x in layers):
        raise CaptureConfigError(
            f"intervention 'layers' must be a list of integers, got: {layers}"
        )

    _validate_direction_section(
        cfg.get("residual_direction", {}), "residual_direction"
    )
    _validate_direction_section(
        cfg.get("shared_expert_intervention", {}), "shared_expert_intervention"
    )
    _validate_direction_section(
        cfg.get("pre_attn_intervention", {}), "pre_attn_intervention"
    )
    _validate_direction_section(
        cfg.get("post_layer_intervention", {}), "post_layer_intervention"
    )

    logit_floor = cfg.get("logit_floor", {})
    if logit_floor.get("enabled", False):
        path = logit_floor.get("floor_values_path")
        if path and not Path(path).exists():
            raise CaptureConfigError(
                f"logit_floor.floor_values_path does not exist: {path}"
            )

    gate_offset = cfg.get("gate_offset", {})
    if gate_offset.get("enabled", True):
        dirs = gate_offset.get("directions", [])
        if isinstance(dirs, list):
            for i, entry in enumerate(dirs):
                path = entry.get("path", "")
                if path and not Path(path).exists():
                    raise CaptureConfigError(
                        f"gate_offset.directions[{i}].path does not exist: {path}"
                    )


def _validate_direction_section(section: dict[str, Any], name: str) -> None:
    """Validate a direction-based intervention section."""
    if not isinstance(section, dict):
        return
    if not section.get("enabled", False):
        return

    if "directions" in section:
        dirs = section["directions"]
        if not isinstance(dirs, list):
            raise CaptureConfigError(
                f"{name}.directions must be a list, got: {type(dirs).__name__}"
            )
        for i, entry in enumerate(dirs):
            path = entry.get("path", "")
            if path and not Path(path).exists():
                raise CaptureConfigError(
                    f"{name}.directions[{i}].path does not exist: {path}"
                )
            alpha = entry.get("alpha", 0.0)
            alpha_per_layer = entry.get("alpha_per_layer", {})
            if alpha == 0.0 and not alpha_per_layer:
                logger.warning(
                    "[config] %s.directions[%d] has alpha=0.0 — this slot is a no-op",
                    name, i,
                )
    else:
        path = section.get("direction_path")
        if not path:
            raise CaptureConfigError(
                f"{name} is enabled but direction_path is not set"
            )
        if not Path(path).exists():
            raise CaptureConfigError(
                f"{name}.direction_path does not exist: {path}"
            )
        alpha = section.get("alpha", 0.0)
        alpha_per_layer = section.get("alpha_per_layer", {})
        if alpha == 0.0 and not alpha_per_layer:
            logger.warning(
                "[config] %s has alpha=0.0 — intervention is a no-op", name
            )


def _apply_deprecation_renames(
    cfg: dict[str, Any],
    renames: dict[str, str],
    config_type: str,
) -> dict[str, Any]:
    """Rename deprecated keys in cfg, logging warnings."""
    for old_key, new_key in renames.items():
        if old_key in cfg:
            if new_key not in cfg:
                cfg[new_key] = cfg.pop(old_key)
                logger.warning(
                    "[config] DEPRECATED: %s config key '%s' renamed to '%s'. "
                    "Update your config file.",
                    config_type,
                    old_key,
                    new_key,
                )
            else:
                cfg.pop(old_key)
                logger.warning(
                    "[config] DEPRECATED: %s config key '%s' ignored (new key '%s' "
                    "already present). Remove the old key.",
                    config_type,
                    old_key,
                    new_key,
                )
    return cfg


def resolve_model_name_mapping(cfg: dict[str, Any]) -> dict[str, int]:
    """Build model_name -> profile_idx mapping from intervention config.

    Returns empty dict when no model_name_to_profile section exists.
    Unknown profile names are logged and skipped.
    """
    name_to_profile = cfg.get("model_name_to_profile", {})
    if not name_to_profile:
        return {}
    profiles = resolve_profiles(cfg)
    profile_name_to_idx = {name: idx for idx, name in enumerate(profiles.keys())}
    result: dict[str, int] = {}
    for model_name, profile_name in name_to_profile.items():
        if profile_name not in profile_name_to_idx:
            logger.warning(
                "[config] model_name_to_profile: '%s' -> '%s' but no profile "
                "'%s' defined — skipped",
                model_name, profile_name, profile_name,
            )
            continue
        result[model_name] = profile_name_to_idx[profile_name]
    return result


def resolve_profiles(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Resolve intervention profiles from config.

    When 'profiles' is present, returns a dict of profile_name -> config.
    When absent, wraps the entire config as a single "default" profile
    for backward compatibility.
    """
    if "profiles" in cfg:
        profiles = cfg["profiles"]
        if not isinstance(profiles, dict) or not profiles:
            raise CaptureConfigError(
                "'profiles' must be a non-empty dict mapping names to configs"
            )
        result: dict[str, dict[str, Any]] = {}
        for name, profile_cfg in profiles.items():
            if not isinstance(profile_cfg, dict):
                raise CaptureConfigError(
                    f"Profile '{name}' must be a dict, got {type(profile_cfg).__name__}"
                )
            merged = {
                "enabled": cfg.get("enabled", True),
                "max_batch_size": cfg.get("max_batch_size", 256),
            }
            if "layers" in profile_cfg:
                merged["layers"] = profile_cfg["layers"]
            elif "layers" in cfg:
                merged["layers"] = cfg["layers"]
            for key in _SECTION_KEYS:
                if key in profile_cfg:
                    merged[key] = profile_cfg[key]
                elif key in INTERVENTION_DEFAULTS:
                    merged[key] = INTERVENTION_DEFAULTS[key]
            result[name] = merged
        return result

    return {"default": cfg}


_DEFAULT_TARGET_LAYERS = frozenset({24, 32, 33, 34, 35, 36, 37, 38})

_SECTION_KEYS = (
    "gate_offset",
    "logit_floor",
    "residual_direction",
    "shared_expert_intervention",
    "pre_attn_intervention",
    "post_layer_intervention",
)


def resolve_target_layers(
    cfg: dict[str, Any],
    section_key: str | None = None,
    warn: bool = True,
) -> set[int]:
    """Resolve target layers from config, inferring from alpha_per_layer when absent.

    When 'layers' is explicitly set in cfg, uses it and validates against the
    section's alpha_per_layer (warns on keys outside the layer set).

    When 'layers' is absent, infers from the section's alpha_per_layer keys.
    Falls back to the 8-layer default only as last resort.
    """
    if "layers" in cfg:
        layers = set(cfg["layers"])
        if warn and section_key:
            _warn_alpha_layer_mismatch(cfg, section_key, layers)
        return layers

    if section_key:
        inferred = _collect_alpha_per_layer_keys(cfg, section_key)
        if inferred:
            if warn:
                logger.warning(
                    "[config] 'layers' not set; inferred %d target layers from "
                    "%s.alpha_per_layer. Set 'layers' explicitly to silence this.",
                    len(inferred), section_key,
                )
            return inferred

    if warn:
        logger.warning(
            "[config] 'layers' not set and no alpha_per_layer to infer from; "
            "using default %s.",
            sorted(_DEFAULT_TARGET_LAYERS),
        )
    return set(_DEFAULT_TARGET_LAYERS)


def infer_enabled(cfg: dict[str, Any]) -> bool:
    """Infer whether intervention is enabled from config.

    Returns the explicit 'enabled' flag if present. Otherwise, returns True
    if any section-level 'enabled' flag is True, with a warning.
    """
    if "enabled" in cfg:
        return bool(cfg["enabled"])

    for key in _SECTION_KEYS:
        section = cfg.get(key, {})
        if isinstance(section, dict) and section.get("enabled", False):
            logger.warning(
                "[config] Top-level 'enabled' missing but %s.enabled=true. "
                "Treating config as enabled. Add '\"enabled\": true' at the "
                "top level to silence this.",
                key,
            )
            return True

    return False


def _collect_alpha_per_layer_keys(cfg: dict[str, Any], section_key: str) -> set[int]:
    """Extract layer indices from a section's alpha_per_layer entries."""
    section = cfg.get(section_key, {})
    if not isinstance(section, dict):
        return set()
    keys: set[int] = set()

    def _add_keys(pla: dict) -> None:
        for k in pla:
            try:
                keys.add(int(k))
            except (ValueError, TypeError):
                logger.warning(
                    "[config] Non-integer key '%s' in %s.alpha_per_layer — skipped",
                    k, section_key,
                )

    pla = section.get("alpha_per_layer", {})
    if isinstance(pla, dict) and pla:
        _add_keys(pla)
    for entry in section.get("directions", []):
        if isinstance(entry, dict):
            d_pla = entry.get("alpha_per_layer", {})
            if isinstance(d_pla, dict) and d_pla:
                _add_keys(d_pla)
    return keys


def _warn_alpha_layer_mismatch(
    cfg: dict[str, Any], section_key: str, layers: set[int]
) -> None:
    """Warn if alpha_per_layer has keys not in the layers set."""
    alpha_keys = _collect_alpha_per_layer_keys(cfg, section_key)
    if not alpha_keys:
        return
    outside = alpha_keys - layers
    if outside:
        sample = sorted(outside)[:10]
        logger.warning(
            "[config] %s.alpha_per_layer has %d key(s) outside 'layers' "
            "(first 10: %s). Those layers will not receive intervention.",
            section_key, len(outside), sample,
        )


def validate_capture_runtime(
    cfg: dict[str, Any],
    *,
    prefill_graph_backend: str | None,
    attn_dp_size: int,
    input_scattered: bool,
    disable_radix_cache: bool | None,
    max_running_requests: int | None,
    decoder_tail_graph_active: bool = False,
) -> list[str]:
    """Check server settings that capture depends on. Raises CaptureConfigError, returns warnings.

    - Prefill CUDA graphs (upstream default "breakable") record the transformer
      body with a single request slot, so per-token slot attribution cannot be
      expressed inside them; capture would silently miss all prefill tokens.
    - DP attention / scattered attention input give each rank a different token
      subset, so rank 0's file would describe only part of each request.
    - Radix (prefix) cache skips cached prefix tokens, so a capture depends on
      what ran before it; serial and parallel runs then disagree.
    """
    errors: list[str] = []
    warnings: list[str] = []
    parallel = bool(cfg.get("parallel_capture", False))

    if prefill_graph_backend not in (None, "disabled"):
        errors.append(
            f"prefill CUDA graph backend is '{prefill_graph_backend}'; capture requires eager prefill. "
            "Launch with --cuda-graph-backend-prefill disabled (decode graphs stay on)."
        )
    # DeepSeek-V4 replay-tail graphs capture the late layers mid-serving, where capture hooks skip (BUG-185).
    if decoder_tail_graph_active:
        errors.append(
            "DeepSeek-V4 decoder replay-tail CUDA graphs are active (SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS > 0); "
            "late-layer capture would be empty after the first long prefill. "
            "Launch with SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=0."
        )
    if attn_dp_size > 1:
        errors.append(f"attn_dp_size={attn_dp_size}: capture supports attention TP only (no DP attention).")
    if input_scattered:
        errors.append("--enable-attn-tp-input-scattered is incompatible with capture.")
    if not parallel and max_running_requests is not None and max_running_requests > 1:
        errors.append(
            f"Legacy (non-parallel) capture requires max_running_requests=1 (got {max_running_requests}). "
            "Enable parallel_capture or set --max-running-requests 1."
        )
    if disable_radix_cache is False:
        warnings.append(
            "radix cache is enabled: cached prefix tokens are not re-prefilled and therefore not "
            "captured, so results depend on request order. Use --disable-radix-cache for capture runs."
        )
    if errors:
        raise CaptureConfigError("[capture] " + " | ".join(errors))
    return warnings

"""Multi-direction (rank-k) pre-attention intervention: control parsing and buffer loading.

Control (per profile, or top level):

    "pre_attn_intervention": {
        "enabled": true,
        "max_directions": 3,                # startup only: 1 = legacy rank-1 path, 2..3 = rank-k path
        "directions": [                     # at most max_directions entries
            {"path": "<layer dict .pt>", "alpha": 0.0, "alpha_per_layer": {"0": 1.5, ...}, "label": "c1"},
            ...
        ]
    }

Per layer l the hook applies  h -= sum_j alpha_{j,l} (h . d_{j,l}) d_{j,l}  (simultaneous, not sequential).
Each direction file is a layer dict (``layer_<i>`` or ``<i>`` keys), a stacked [L, H] tensor, or
``{"direction": [L, H]}``; vectors are normalized on load. Refused (CaptureConfigError, never repaired):
more entries than the registered slots, a non-orthonormal set at a layer (|d_i . d_j| > ORTHO_TOL after
normalization), a direction with alpha != 0 at a target layer that has no vector for it, a missing file.
The legacy single ``direction_path`` form is accepted in rank-k mode as slot 0.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch

from sglang.srt.capture.config import CaptureConfigError, resolve_target_layers

logger = logging.getLogger(__name__)

ORTHO_TOL = 1e-3
# Rank-k slots; the path is fixed at startup by max_directions (1 = the legacy rank-1 code, unchanged).
PRE_ATTN_MAX_DIRS = 3
_cache: dict[tuple[str, int, int], Any] = {}


def max_directions_of(cfg: dict[str, Any], profiles: dict[str, dict[str, Any]]) -> int:
    """The startup ``pre_attn_intervention.max_directions`` (default 1); all settings must agree."""
    vals = set()
    for c in [cfg, *profiles.values()]:
        sec = c.get("pre_attn_intervention") if isinstance(c, dict) else None
        if isinstance(sec, dict) and "max_directions" in sec:
            vals.add(sec["max_directions"])
    if not vals:
        return 1
    if len(vals) > 1:
        raise CaptureConfigError(f"pre_attn_intervention.max_directions differs across profiles: {sorted(vals)}")
    k = next(iter(vals))
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= PRE_ATTN_MAX_DIRS:
        raise CaptureConfigError(f"pre_attn_intervention.max_directions must be an int in 1..{PRE_ATTN_MAX_DIRS}, got {k!r}")
    return k


def entries_of(section: dict[str, Any]) -> list[dict[str, Any]]:
    """Direction entries of a pre_attn section; the legacy single form becomes one entry."""
    if "directions" in section:
        dirs = section["directions"]
        if not isinstance(dirs, list):
            raise CaptureConfigError("pre_attn_intervention.directions must be a list")
        return dirs
    if section.get("direction_path"):
        e = {"path": section["direction_path"], "alpha": section.get("alpha", 0.0), "label": "default"}
        if section.get("alpha_per_layer"):
            e["alpha_per_layer"] = section["alpha_per_layer"]
        return [e]
    return []


def _load(path: str):
    st = Path(path).stat()
    key = (path, st.st_mtime_ns, st.st_size)
    if key not in _cache:
        _cache.clear()  # keep one generation only
        _cache[key] = torch.load(path, weights_only=True, map_location="cpu")
    return _cache[key]


def _layer_vec(directions, i: int) -> torch.Tensor | None:
    stacked = None
    if isinstance(directions, torch.Tensor) and directions.dim() == 2:
        stacked = directions
    elif isinstance(directions, dict) and isinstance(directions.get("direction"), torch.Tensor) \
            and directions["direction"].dim() == 2:
        stacked = directions["direction"]
    if stacked is not None:
        return stacked[i].float() if i < stacked.shape[0] else None
    if isinstance(directions, dict):
        key = f"layer_{i}" if f"layer_{i}" in directions else str(i)
        if key in directions:
            return directions[key].float()
    return None


def _alpha(entry: dict[str, Any], i: int) -> float:
    raw = entry.get("alpha", 0.0)
    base = 0.0 if isinstance(raw, str) else float(raw)
    return float(entry.get("alpha_per_layer", {}).get(str(i), base))


def compute(layers: list, cfg: dict[str, Any], n_slots: int) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """{layer: (dirs [n_slots, H], alphas [n_slots])} for every target layer; raises on any refusal."""
    section = cfg.get("pre_attn_intervention", {})
    if not isinstance(section, dict) or not section.get("enabled", False):
        return {}
    entries = entries_of(section)
    if len(entries) > n_slots:
        raise CaptureConfigError(
            f"pre_attn_intervention has {len(entries)} directions but the server was started with "
            f"max_directions={n_slots} (restart needed to change it)")
    loaded = []
    for j, e in enumerate(entries):
        path = e.get("path", "")
        if not path or not Path(path).exists():
            raise CaptureConfigError(f"pre_attn_intervention.directions[{j}].path does not exist: {path}")
        loaded.append(_load(path))
    out = {}
    for i in sorted(resolve_target_layers(cfg, section_key="pre_attn_intervention", warn=False)):
        if i >= len(layers) or not hasattr(layers[i], "_pre_attn_dirs_p"):
            continue
        h = layers[i]._pre_attn_dirs_p.shape[-1]
        dirs = torch.zeros(n_slots, h, dtype=torch.float32)
        alphas = torch.zeros(n_slots, dtype=torch.float32)
        present = []
        for j, (e, d) in enumerate(zip(entries, loaded)):
            v = _layer_vec(d, i)
            a = _alpha(e, i)
            if v is None:
                if a != 0.0:
                    raise CaptureConfigError(
                        f"pre_attn_intervention.directions[{j}] has alpha {a} at layer {i} but no vector for it")
                continue
            if v.numel() != h:
                raise CaptureConfigError(f"pre_attn_intervention.directions[{j}] layer {i}: size {v.numel()} != {h}")
            dirs[j] = v / (v.norm() + 1e-8)
            alphas[j] = a
            present.append(j)
        if len(present) > 1:
            g = dirs[present] @ dirs[present].T
            off = (g - torch.eye(len(present))).abs().max().item()
            if off > ORTHO_TOL:
                raise CaptureConfigError(
                    f"pre_attn_intervention directions at layer {i} are not orthonormal "
                    f"(max |D D^T - I| = {off:.2e} > {ORTHO_TOL})")
        out[i] = (dirs, alphas)
    return out


def apply(layers: list, cfg: dict[str, Any], profile_idx: int) -> int:
    """Zero this profile's rank-k buffers on every registered layer, then load ``cfg``; returns the layer
    count loaded. Raises CaptureConfigError before touching any buffer if the config is refused."""
    regs = [lyr for lyr in layers if hasattr(lyr, "_pre_attn_dirs_p")]
    if not regs:
        return 0
    vals = compute(layers, cfg, regs[0]._pre_attn_dirs_p.shape[1])
    for lyr in regs:
        lyr._pre_attn_dirs_p[profile_idx].zero_()
        lyr._pre_attn_alphas_p[profile_idx].zero_()
    for i, (dirs, alphas) in vals.items():
        layers[i]._pre_attn_dirs_p[profile_idx].copy_(dirs.to(layers[i]._pre_attn_dirs_p.device))
        layers[i]._pre_attn_alphas_p[profile_idx].copy_(alphas.to(layers[i]._pre_attn_alphas_p.device))
    return len(vals)

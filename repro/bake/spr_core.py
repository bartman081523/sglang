#!/usr/bin/env python3
"""Subspace-preserving FP8 requantization (SPR) for a rank-1 weight bake (GLM-5.3 pre_attn bake v2).

Design: repro/docs/bake.md. Target  W' = W (I - alpha d d^T)  for a
weight W stored as float8_e4m3fn codes with fp32 per-block (128 x 128) scales ``scale_inv`` (W = code * scale).

SPR keeps every block scale and starts from the ORIGINAL codes. In each output row i it moves a minimal set of
codes by one e4m3 step, chosen so that the realised change along d,  sum_j (W_q - W)_ij d_j, matches the target
t_i = -alpha (W_i . d). Everything else stays bit-identical to the source codes.

One-step SPR saturates at large alpha, so every FP8 tensor gets three candidates on the
vendor scales (SPR; RTN of W'; B4 = RTN anchor + one-step corrections of the remaining along-d residual) and ``select``
picks one by a fixed rule.

Pure functions on torch tensors (CPU). No file I/O here; the shard tool imports this module.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

FP8 = torch.float8_e4m3fn
FP8_MAX_BITS = 0x7E          # 448.0, the largest finite e4m3fn magnitude (0x7F is NaN)
BLOCK = 128


def dequant(codes: torch.Tensor, scale_inv: torch.Tensor, block: int = BLOCK) -> torch.Tensor:
    """FP8 codes [R, C] + per-block scale_inv [ceil(R/b), ceil(C/b)] -> fp32 [R, C]."""
    s = scale_inv.float().repeat_interleave(block, 0).repeat_interleave(block, 1)
    return codes.float() * s[: codes.shape[0], : codes.shape[1]]


def block_scale_map(scale_inv: torch.Tensor, shape, block: int = BLOCK) -> torch.Tensor:
    s = scale_inv.float().repeat_interleave(block, 0).repeat_interleave(block, 1)
    return s[: shape[0], : shape[1]]


def _bits(codes: torch.Tensor) -> torch.Tensor:
    return codes.view(torch.uint8).to(torch.int16)


def _from_bits(bits: torch.Tensor) -> torch.Tensor:
    return bits.to(torch.uint8).view(FP8)


def step_codes(codes: torch.Tensor, direction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The adjacent e4m3fn code in value-direction ``direction`` (+1 / -1 per element).

    Returns (new_codes, valid). Invalid: would leave the finite range (|value| = 448 moving outward) or the code
    is NaN. Zero (+0 / -0) steps to the smallest subnormal of the requested sign.
    """
    b = _bits(codes)
    sign = (b & 0x80) != 0
    mag = b & 0x7F
    is_nan = mag == 0x7F
    up = direction > 0
    # Moving away from zero: magnitude +1. Towards zero: magnitude -1. At zero: the smallest subnormal of that sign.
    away = (up & ~sign) | (~up & sign)
    at_zero = mag == 0
    new_mag = torch.where(away, mag + 1, mag - 1)
    new_sign = sign
    new_mag = torch.where(at_zero, torch.ones_like(mag), new_mag)
    new_sign = torch.where(at_zero, ~up, new_sign)
    valid = ~is_nan & ~(away & ~at_zero & (mag >= FP8_MAX_BITS))
    new_bits = (new_sign.to(torch.int16) << 7) | new_mag
    new_bits = torch.where(valid, new_bits, b)
    return _from_bits(new_bits), valid


@dataclass
class SprStats:
    preserved_fraction: float      # M1: <(W_q - W) d, t> / ||t||^2
    along_d_residual: float        # M2: ||(W_q - W') d|| / ||t||
    off_d_rel: float               # M3: ||(W_q - W)(I - d d^T)|| / ||W||   (W' - W is purely along d)
    changed_codes: int
    changed_per_row_max: int
    rows: int
    changed_per_row_mean: float = 0.0
    off_d_vs_grid_mean: float = 0.0  # M3g: per row ||off-d change|| / sqrt(sum_j u_ij^2 / 12) (FP8 grid RMS noise)
    off_d_vs_grid_max: float = 0.0
    along_d_abs: float = 0.0         # M2_abs: ||(W_q - W') d|| / ||W d||  (= |alpha| * M2)


# The selection rule, fixed before any real-weight run.
M1_MIN = 0.99
M2_MAX = 0.02
M2_ABS_MAX = 0.005
TIE_ORDER = ("SPR", "B4", "RTN")
B4_ROUNDS = 4


def target_along_d(w: torch.Tensor, d: torch.Tensor, alpha: float) -> torch.Tensor:
    return -alpha * (w @ d)


def _greedy_round(codes: torch.Tensor, s: torch.Tensor, d: torch.Tensor, r: torch.Tensor,
                  passes: int = 8) -> torch.Tensor:
    """One-code moves on ``codes`` that push each row's along-d change towards the signed target ``r`` [R].

    Per row the candidate steps are the per-element one-code moves in value direction sign(r_i) * sign(d_j); each has
    a contribution g_ij = (new_ij - old_ij) * d_j of the sign of r_i. Take them greedily, largest |g| first, while
    each kept step reduces |residual|, then up to ``passes`` refinement passes over the smaller steps.
    """
    sgn_r = torch.sign(r)
    dirn = sgn_r[:, None] * torch.sign(d)[None, :]                    # value direction per element
    dirn = torch.where(dirn == 0, torch.ones_like(dirn), dirn)
    new_codes, valid = step_codes(codes, dirn)
    delta = (new_codes.float() - codes.float()) * s                   # value change of the one-code step
    g = delta * d[None, :]                                            # contribution along d, sign of r (or 0)
    g = torch.where(valid & (torch.sign(g) == sgn_r[:, None]) & (sgn_r[:, None] != 0), g.abs(), torch.zeros_like(g))
    gs, order = torch.sort(g, dim=1, descending=True)
    csum = torch.cumsum(gs, dim=1)
    # Stage 1: the longest prefix (largest steps first) in which every step reduces |residual|:
    # step m reduces it iff csum_{m-1} + g_m/2 < |r|, i.e. csum_m - g_m/2 < |r|.
    ok = ((csum - gs / 2) < r.abs()[:, None]) & (gs > 0)
    prefix = torch.cumprod(ok.to(torch.int8), dim=1).bool()
    take = torch.zeros_like(prefix)
    take.scatter_(1, order, prefix)
    # Stage 2: per row take the largest untaken step with 0 < g < 2 * residual (it strictly reduces |residual|).
    resid = r.abs() - (g * take).sum(1)
    for _ in range(passes):
        cand = torch.where(~take & (g > 0) & (g < 2 * resid[:, None]), g, torch.zeros_like(g))
        best, idx = cand.max(dim=1)
        hit = best > 0
        if not bool(hit.any()):
            break
        take[hit, idx[hit]] = True
        resid = resid - torch.where(hit, best, torch.zeros_like(best))
    return torch.where(take, new_codes, codes)


def spr_requant(codes: torch.Tensor, scale_inv: torch.Tensor, d: torch.Tensor, alpha: float,
                block: int = BLOCK, passes: int = 8) -> tuple[torch.Tensor, SprStats]:
    """SPR bake of W (I - alpha d d^T) onto the original FP8 grid. Returns (new_codes, stats)."""
    assert codes.dtype == FP8 and codes.dim() == 2
    d = d.float()
    assert abs(float(d.norm()) - 1.0) < 1e-4, "d must be unit-norm"
    s = block_scale_map(scale_inv, codes.shape, block)
    t = target_along_d(codes.float() * s, d, alpha)
    out = _greedy_round(codes, s, d, t, passes)
    return out, spr_stats(codes, out, scale_inv, d, alpha, block)


def b4_requant(codes: torch.Tensor, scale_inv: torch.Tensor, d: torch.Tensor, alpha: float,
               block: int = BLOCK, rounds: int = B4_ROUNDS) -> tuple[torch.Tensor, SprStats]:
    """B4: RTN(W') on the vendor scales, then up to ``rounds`` one-step greedy rounds against the
    remaining signed along-d residual t - ((W_q - W) d), each from the current codes; stops early when a round
    changes nothing. Returns (new_codes, stats)."""
    assert codes.dtype == FP8 and codes.dim() == 2
    d = d.float()
    assert abs(float(d.norm()) - 1.0) < 1e-4, "d must be unit-norm"
    s = block_scale_map(scale_inv, codes.shape, block)
    w0 = codes.float() * s
    t = target_along_d(w0, d, alpha)
    cur = rtn_requant(codes, scale_inv, d, alpha, block)
    for _ in range(rounds):
        r = t - ((cur.float() * s - w0) @ d)
        nxt = _greedy_round(cur, s, d, r)
        if torch.equal(nxt.view(torch.uint8), cur.view(torch.uint8)):
            break
        cur = nxt
    return cur, spr_stats(codes, cur, scale_inv, d, alpha, block)


def qualifies(st: SprStats) -> bool:
    """The selection rule: (M1 >= 0.99 and M2 <= 0.02) or M2_abs <= 0.005."""
    return (st.preserved_fraction >= M1_MIN and st.along_d_residual <= M2_MAX) or st.along_d_abs <= M2_ABS_MAX


def select(codes: torch.Tensor, scale_inv: torch.Tensor, d: torch.Tensor, alpha: float,
           block: int = BLOCK) -> tuple[str | None, torch.Tensor | None, dict[str, SprStats]]:
    """All three candidates and the chosen one: (method or None if refused, its codes, stats)."""
    spr, st_spr = spr_requant(codes, scale_inv, d, alpha, block)
    rtn = rtn_requant(codes, scale_inv, d, alpha, block)
    b4, st_b4 = b4_requant(codes, scale_inv, d, alpha, block)
    cands = {"SPR": (spr, st_spr), "B4": (b4, st_b4), "RTN": (rtn, spr_stats(codes, rtn, scale_inv, d, alpha, block))}
    stats = {m: st for m, (_c, st) in cands.items()}
    ok = [(st.off_d_rel, TIE_ORDER.index(m), m) for m, st in stats.items() if qualifies(st)]
    if not ok:
        return None, None, stats
    m = min(ok)[2]
    return m, cands[m][0], stats


def coherence(codes: torch.Tensor, scale_inv: torch.Tensor, d: torch.Tensor, block: int = BLOCK) -> dict[str, float]:
    """Report-only readout: median / p99 / max over rows of |W_i . d| / ||W_i|| (rows of norm 0 count as 0)."""
    w = dequant(codes, scale_inv, block)
    n = w.norm(dim=1)
    c = torch.where(n > 0, (w @ d.float()).abs() / n.clamp_min(1e-30), torch.zeros_like(n))
    return {"median": float(c.median()), "p99": float(torch.quantile(c, 0.99)), "max": float(c.max())}


def rtn_requant(codes: torch.Tensor, scale_inv: torch.Tensor, d: torch.Tensor, alpha: float,
                block: int = BLOCK) -> torch.Tensor:
    """RTN of W' on the SAME vendor scales: candidate RTN and B4's anchor (2026-09 re-derived scales)."""
    s = block_scale_map(scale_inv, codes.shape, block)
    w = codes.float() * s
    w_new = w - alpha * torch.outer(w @ d.float(), d.float())
    # A zero-scale block (all-zero vendor block) can only hold 0; never divide by 0 (0/0 would be a NaN code).
    q = torch.where(s > 0, w_new / s.clamp_min(1e-30), torch.zeros_like(w_new))
    return q.clamp(-448.0, 448.0).to(FP8)


def grid_spacing(codes: torch.Tensor, scale_inv: torch.Tensor, block: int = BLOCK) -> torch.Tensor:
    """Local code spacing u_ij in value units: the +value step's size, or the -value step's where + is invalid."""
    s = block_scale_map(scale_inv, codes.shape, block)
    up, vu = step_codes(codes, torch.ones(codes.shape))
    dn, vd = step_codes(codes, -torch.ones(codes.shape))
    du = (up.float() - codes.float()).abs()
    dd = (dn.float() - codes.float()).abs()
    return torch.where(vu, du, torch.where(vd, dd, torch.zeros_like(du))) * s


def spr_stats(codes_old, codes_new, scale_inv, d, alpha, block: int = BLOCK) -> SprStats:
    d = d.float()
    w = dequant(codes_old, scale_inv, block)
    wq = dequant(codes_new, scale_inv, block)
    t = target_along_d(w, d, alpha)
    realised = (wq - w) @ d
    tn2 = float(t @ t)
    pres = float(realised @ t) / tn2 if tn2 > 0 else 1.0
    w_target = w + torch.outer(t, d)                                  # W' = W (I - alpha d d^T) = W + t d^T
    resid_norm = float(((wq - w_target) @ d).norm())
    along = resid_norm / (tn2 ** 0.5) if tn2 > 0 else 0.0
    wd_norm = float((w @ d).norm())
    along_abs = resid_norm / wd_norm if wd_norm > 0 else 0.0
    dw = wq - w
    off = dw - torch.outer(dw @ d, d)
    off_rel = float(off.norm() / w.norm()) if float(w.norm()) > 0 else 0.0
    changed = (codes_new.view(torch.uint8) != codes_old.view(torch.uint8))
    noise = (grid_spacing(codes_old, scale_inv, block) ** 2 / 12.0).sum(1).sqrt()
    ratio = off.norm(dim=1) / noise.clamp_min(1e-30)
    per_row = changed.sum(1).float()
    return SprStats(preserved_fraction=pres, along_d_residual=along, off_d_rel=off_rel,
                    changed_codes=int(changed.sum()), changed_per_row_max=int(per_row.max()) if changed.numel() else 0,
                    rows=codes_old.shape[0], changed_per_row_mean=float(per_row.mean()) if changed.numel() else 0.0,
                    off_d_vs_grid_mean=float(ratio.mean()), off_d_vs_grid_max=float(ratio.max()),
                    along_d_abs=along_abs)


def bake_bf16(w: torch.Tensor, d: torch.Tensor, alpha: float) -> torch.Tensor:
    """Exact W (I - alpha d d^T) in fp32, cast once to the weight's dtype (bf16 indexer.weights_proj)."""
    wf = w.float()
    d = d.float()
    return (wf - alpha * torch.outer(wf @ d, d)).to(w.dtype)

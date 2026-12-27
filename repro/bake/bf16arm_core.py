#!/usr/bin/env python3
"""BF16 comparison arm of the GLM-5.3 pre_attn bake: pure functions (repro/docs/bake.md, BF16 route).

Route: edit the BF16 weights exactly in fp32 (W' = W (I - alpha d d^T)), then requantize to e4m3 with our own block
recipe, and compare with the vendor FP8 checkpoint.

Our recipe (the vendor's is unknown; bake_report.json records how far ours lands from it):
- block layout [128, 128]; scale_inv = amax(|block|) / 448 in fp32; codes = RTN(W / scale_inv) to float8_e4m3fn;
- an all-zero block gets scale_inv 0 and codes 0 (never 0/0);
- W / scale_inv is clamped to [-448, 448] before the cast (fp32 rounding can land a hair above 448).
The torch cast fp32 -> float8_e4m3fn rounds to nearest, ties to even.

Pure tensor functions; no file I/O. They run on CPU or CUDA with the same fp32 arithmetic.
"""
from __future__ import annotations

import torch

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
BLOCK = 128


def edit_fp32(w: torch.Tensor, d: torch.Tensor, alpha: float) -> torch.Tensor:
    """Exact W (I - alpha d d^T) in fp32 (no intermediate bf16 rounding)."""
    wf = w.float()
    d = d.float().to(wf.device)
    return wf - alpha * torch.outer(wf @ d, d)


def _block_view(w: torch.Tensor, block: int) -> tuple[torch.Tensor, int, int]:
    r, c = w.shape
    rb, cb = -(-r // block), -(-c // block)
    pad = torch.zeros(rb * block, cb * block, dtype=w.dtype, device=w.device)
    pad[:r, :c] = w
    return pad.view(rb, block, cb, block), rb, cb


def quant_rtn_block(w: torch.Tensor, block: int = BLOCK) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 [R, C] -> (float8_e4m3fn codes [R, C], fp32 scale_inv [ceil(R/b), ceil(C/b)]) by our recipe."""
    if w.dim() != 2:
        raise ValueError(f"expected a 2-D weight, got shape {tuple(w.shape)}")
    wf = w.float()
    if not bool(torch.isfinite(wf).all()):
        raise ValueError("non-finite weight values")
    v, rb, cb = _block_view(wf, block)
    amax = v.abs().amax(dim=(1, 3))                      # [rb, cb]
    scale = amax / FP8_MAX
    s = scale.repeat_interleave(block, 0).repeat_interleave(block, 1)[: wf.shape[0], : wf.shape[1]]
    q = torch.where(s > 0, wf / s.clamp_min(1e-30), torch.zeros_like(wf))
    codes = q.clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return codes, scale


def dequant(codes: torch.Tensor, scale_inv: torch.Tensor, block: int = BLOCK) -> torch.Tensor:
    s = scale_inv.float().repeat_interleave(block, 0).repeat_interleave(block, 1)
    return codes.float() * s[: codes.shape[0], : codes.shape[1]].to(codes.device)


def drift(codes: torch.Tensor, scale: torch.Tensor, ref_codes: torch.Tensor, ref_scale: torch.Tensor,
          block: int = BLOCK) -> dict:
    """B-D statistics of (codes, scale) against a reference FP8 tensor (the vendor's), plus the sums for pooling."""
    same = codes.view(torch.uint8) == ref_codes.view(torch.uint8)
    a, b = scale.float(), ref_scale.float()
    both = (a > 0) & (b > 0)
    lr = (a[both] / b[both]).log2().abs() if bool(both.any()) else torch.zeros(0)
    w, wr = dequant(codes, scale, block), dequant(ref_codes, ref_scale, block)
    diff2, ref2 = float(((w - wr) ** 2).sum()), float((wr ** 2).sum())
    return {"numel": codes.numel(), "codes_identical": int(same.sum()),
            "codes_identical_frac": float(same.float().mean()) if codes.numel() else 1.0,
            "blocks": scale.numel(), "scale_zero_mismatch": int(((a > 0) != (b > 0)).sum()),
            "scale_log2_abs_mean": float(lr.mean()) if lr.numel() else 0.0,
            "scale_log2_abs_max": float(lr.max()) if lr.numel() else 0.0, "scale_log2_abs_sum": float(lr.sum()),
            "scale_log2_n": int(lr.numel()),
            "rel_err": (diff2 ** 0.5) / (ref2 ** 0.5) if ref2 > 0 else (0.0 if diff2 == 0 else float("inf")),
            "diff2": diff2, "ref2": ref2}


def quant_err(w_true: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor, block: int = BLOCK) -> dict:
    """||dequant - W_true|| / ||W_true|| (and the sums), W_true being the fp32 BF16 source."""
    wt = w_true.float()
    e2, t2 = float(((dequant(codes, scale, block) - wt) ** 2).sum()), float((wt ** 2).sum())
    return {"rel_err": (e2 ** 0.5) / (t2 ** 0.5) if t2 > 0 else (0.0 if e2 == 0 else float("inf")), "err2": e2,
            "true2": t2}


def ref_stats(wq: torch.Tensor, w_ref: torch.Tensor, d: torch.Tensor, alpha: float) -> dict:
    """B-M1 against a reference weight R: the edit's target change along d is t = -alpha R d.
    M1 = (Wq - R) d . t / ||t||^2 (preserved fraction); M2 = ||(Wq - R(I - alpha d d^T)) d|| / ||t||;
    M2_abs = the same residual / ||R d||; M3 = ||off-d part of (Wq - R)|| / ||R||  (as spr_core.spr_stats)."""
    wq, r = wq.float(), w_ref.float()
    d = d.float().to(r.device)
    rd = r @ d
    t = -alpha * rd
    realised = (wq - r) @ d
    tn2 = float(t @ t)
    m1 = float(realised @ t) / tn2 if tn2 > 0 else 1.0
    resid = float((realised - t).norm())
    dw = wq - r
    off = dw - torch.outer(dw @ d, d)
    rn = float(r.norm())
    return {"M1": m1, "M2": resid / (tn2 ** 0.5) if tn2 > 0 else 0.0,
            "M2_abs": resid / float(rd.norm()) if float(rd.norm()) > 0 else 0.0,
            "M3": float(off.norm()) / rn if rn > 0 else 0.0}


def nan_codes(codes: torch.Tensor) -> int:
    """e4m3fn has NaN at 0x7F / 0xFF only."""
    b = codes.view(torch.uint8)
    return int(((b & 0x7F) == 0x7F).sum())

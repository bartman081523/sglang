#!/usr/bin/env python3
"""CPU unit tests for spr_core.py (GLM-5.3 pre_attn bake v2, SPR). Synthetic FP8 blocks only; no weights.
  S1 step_codes: every finite e4m3fn code moves to the ADJACENT representable value in the requested direction
     (checked against the sorted table of all 254 finite values); +-448 outward and NaN are invalid; +-0 steps to
     the smallest subnormal of the requested sign
  S2 the CHOSEN method qualifies at every alpha of a synthetic 78-value sweep over [-3, 8.6] and at the
     extended grid 8.6 / 10 / 12 / -3 / -5, on the Gaussian fixture at H = 6144
  S3 RTN on the same scales loses most of the bake at small alpha (the 2026-09 failure mode): M1_rtn < 0.9 at 0.34
  S4 SPR changes codes only by one step each, never to NaN, never past +-448, and leaves scale_inv untouched
  S5 per-row along-d residual bound for the chosen method where it is SPR or B4: |((W_q - W') d)_i| <= 0.5 max_j |g_ij|
     over the one-step candidates of the FINAL codes (+ fp32 eps), on rows whose last greedy round made no change
  S10 forced winners: SPR at alpha 0.0867 (via M2_abs), B4 at alpha 3, RTN on the coherent fixture at alpha 3.2749
  S11 none qualifies (coherent fixture, alpha 12): select returns no method
  S12 RTN never writes NaN, also for an all-zero block (scale 0); chosen codes valid, |v| <= 448
  S13 coherence readout equals its definition
  S6 alpha 0 -> codes unchanged; M1 defined as 1
  S7 bf16 bake is the exact fp32 formula cast once
  S8 the M3 off-d statistic equals its definition computed independently
  S9 M3g (off-d change vs the row's FP8 grid RMS noise) equals its definition; grid_spacing at binade edges and for
     negative codes is the true distance to the neighbouring value (checked on hand-picked codes)
  (S1 is exhaustive over all 256 codes in both value directions, so negative codes, binade edges, +-0 and the
   subnormals are all covered against the sorted value table, in VALUE space)
Run: python3 -I -B test_spr_core.py   (exit 0 = all pass; needs torch with float8_e4m3fn)
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("spr_core", HERE / "spr_core.py")
S = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = S  # dataclasses resolve string annotations via sys.modules
spec.loader.exec_module(S)
fails = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name}" + ("" if cond else f"  [{str(detail)[:400]}]"))
    if not cond:
        fails.append(name)


g = torch.Generator().manual_seed(20261220)


def synth(rows=256, cols=1024, block=128, coherent=False):
    """FP8 codes + block scales resembling a real projection: per-block max-abs scaling of a Gaussian.
    coherent: rows get a planted component c_i ||W_i|| d, c_i ~ U(0, 0.3) (stress fixture)."""
    w = torch.randn(rows, cols, generator=g) * 0.02
    w *= (1 + 3 * torch.rand(rows, 1, generator=g))       # row-norm spread
    d0 = torch.randn(cols, generator=g)
    d0 = d0 / d0.norm()
    if coherent:
        w = w + 0.3 * torch.rand(rows, 1, generator=g) * w.norm(dim=1, keepdim=True) * d0[None, :]
    sr, sc = -(-rows // block), -(-cols // block)
    scale = torch.empty(sr, sc)
    codes = torch.empty(rows, cols, dtype=S.FP8)
    for i in range(sr):
        for j in range(sc):
            b = w[i * block:(i + 1) * block, j * block:(j + 1) * block]
            sv = float(b.abs().max()) / 448.0
            scale[i, j] = sv
            codes[i * block:(i + 1) * block, j * block:(j + 1) * block] = (b / sv).to(S.FP8)
    return codes, scale, d0


# S1
allb = torch.arange(256, dtype=torch.int16).to(torch.uint8).view(S.FP8)
vals = allb.float()
finite = ~torch.isnan(vals)
table = torch.unique(vals[finite])             # sorted unique finite values (+0 and -0 collapse)
ok = True
for code_bits in range(256):
    c = torch.tensor([code_bits], dtype=torch.int16).to(torch.uint8).view(S.FP8)
    v = float(c.float())
    for dirn in (1, -1):
        nc, valid = S.step_codes(c, torch.tensor([float(dirn)]))
        if v != v:                               # NaN
            ok &= not bool(valid)
            continue
        idx = int(torch.searchsorted(table, torch.tensor([v])))
        nxt = idx + 1 if dirn > 0 else idx - 1
        if nxt < 0 or nxt >= len(table):
            ok &= not bool(valid)
            continue
        nv = float(nc.float())
        if v == 0.0:
            ok &= bool(valid) and nv == float(table[nxt]) and nv != 0.0
        else:
            ok &= bool(valid) and nv == float(table[nxt])
check("S1 step_codes = adjacent e4m3fn value; +-448 outward / NaN invalid; 0 -> smallest subnormal", ok)

# S2 / S3 / S5 (the chosen method)
ALPHA_SWEEP = [round(-3.0 + k * (8.6 + 3.0) / 77, 4) for k in range(78)]  # synthetic: 78 values over [-3, 8.6]
assert len(ALPHA_SWEEP) == 78
GRID_EXT = [8.6, 10.0, 12.0, -3.0, -5.0]
picked, bad2, s5_cases = {}, [], []
for alpha in ALPHA_SWEEP + GRID_EXT:
    codes, scale, d = synth(rows=32, cols=6144)
    m, out, stats = S.select(codes, scale, d, alpha)
    picked[m] = picked.get(m, 0) + 1
    if m is None or not S.qualifies(stats[m]):
        bad2.append((alpha, {k: (v.preserved_fraction, v.along_d_residual, v.along_d_abs) for k, v in stats.items()}))
    elif m in ("SPR", "B4") and abs(alpha) in (0.0867, 0.0146, 3.0342, 5.0, 8.6):
        s5_cases.append((alpha, m, codes, scale, d, out))
print(f"  S2 methods over {len(ALPHA_SWEEP) + len(GRID_EXT)} alphas: {picked}")
check("S2 the chosen method qualifies over the alpha sweep and the extended grid (H 6144)", not bad2, bad2)

codes, scale, d = synth()
st_rtn = S.spr_stats(codes, S.rtn_requant(codes, scale, d, 0.34), scale, d, 0.34)
print(f"  S3 RTN M1 at alpha 0.34: {st_rtn.preserved_fraction:.4f}")
check("S3 RTN loses the bake at small alpha (M1_rtn < 0.9 at 0.34)", st_rtn.preserved_fraction < 0.9,
      st_rtn.preserved_fraction)

st, codes, scale, d, out = (lambda c, s, dd: (S.spr_requant(c, s, dd, 1.0)[1], c, s, dd, S.spr_requant(c, s, dd, 1.0)[0]))(*synth())
ob, nb = codes.view(torch.uint8).to(torch.int16), out.view(torch.uint8).to(torch.int16)
ch = ob != nb
mag_o, mag_n = ob & 0x7F, nb & 0x7F
one_step = torch.where(((ob & 0x80) == (nb & 0x80)), (mag_o - mag_n).abs() == 1, (mag_o + mag_n) == 1)
s4 = bool(one_step[ch].all()) and not bool(torch.isnan(out.float()).any()) and bool((out.float().abs() <= 448).all())
scale_before = scale.clone()
S.spr_requant(codes, scale, d, 1.0)
S.b4_requant(codes, scale, d, 3.0)
S.rtn_requant(codes, scale, d, 3.0)
check("S4 SPR candidate: one code step per changed element, no NaN, no |v| > 448; no method touches scale_inv",
      s4 and torch.equal(scale, scale_before), (int(ch.sum()), bool(one_step[ch].all())))

ok5, n5 = True, 0
for alpha, m, codes, scale, d, out in s5_cases:
    s = S.block_scale_map(scale, codes.shape)
    w0 = codes.float() * s
    t_ = -alpha * (w0 @ d)
    # The bound is about the LAST greedy round: SPR's only round starts from the source codes; B4's 4th round starts
    # from the codes after 3 rounds (equal to the final codes if it stopped early).
    start = codes if m == "SPR" else S.b4_requant(codes, scale, d, alpha, rounds=S.B4_ROUNDS - 1)[0]
    r = t_ - ((start.float() * s - w0) @ d)
    dirn = torch.sign(r)[:, None] * torch.sign(d)[None, :]
    nc, valid = S.step_codes(start, torch.where(dirn == 0, torch.ones_like(dirn), dirn))
    gg = ((nc.float() - start.float()) * s * d[None, :])
    gg = torch.where(valid & (torch.sign(gg) == torch.sign(r)[:, None]), gg.abs(), torch.zeros_like(gg))
    resid = t_ - ((out.float() * s - w0) @ d)
    # Rows whose available steps cannot reach |r| at all are capacity-limited; the bound is claimed only elsewhere.
    room = gg.sum(1) >= r.abs()
    n5 += int(room.sum())
    ok5 &= bool((resid.abs()[room] <= 0.5 * gg.max(1).values[room] + 1e-6 * (t_.abs()[room] + 1)).all())
print(f"  S5 rows checked: {n5} over {len(s5_cases)} tensors")
check("S5 per-row along-d bound for the chosen SPR/B4 (last greedy round, rows not capacity-limited)", ok5 and n5 > 0, n5)

codes, scale, d = synth()
out0, st0 = S.spr_requant(codes, scale, d, 0.0)
check("S6 alpha 0 -> unchanged, M1 = 1", torch.equal(out0.view(torch.uint8), codes.view(torch.uint8))
      and st0.preserved_fraction == 1.0 and st0.changed_codes == 0)

wb = (torch.randn(32, 1024, generator=g) * 0.02).to(torch.bfloat16)
db = torch.randn(1024, generator=g); db /= db.norm()
exp = (wb.float() - 2.5 * torch.outer(wb.float() @ db, db)).to(torch.bfloat16)
check("S7 bf16 bake = exact fp32 formula cast once", torch.equal(S.bake_bf16(wb, db, 2.5), exp))

codes, scale, d = synth()
out, st = S.b4_requant(codes, scale, d, 3.0)
w = S.dequant(codes, scale); wq = S.dequant(out, scale)
proj = torch.eye(d.numel()) - torch.outer(d, d)
m3 = float(((wq - w) @ proj).norm() / w.norm())
resid8 = ((wq - (w - 3.0 * torch.outer(w @ d, d))) @ d).norm()
m2abs = float(resid8 / (w @ d).norm())
check("S8 M3 = ||(W_q - W)(I - d d^T)|| / ||W||; M2_abs = ||(W_q - W') d|| / ||W d||",
      abs(m3 - st.off_d_rel) <= 1e-6 + 1e-4 * m3 and abs(m2abs - st.along_d_abs) <= 1e-6 + 1e-4 * m2abs,
      (m3, st.off_d_rel, m2abs, st.along_d_abs))

spc = S.grid_spacing(codes, scale)
s_map = S.block_scale_map(scale, codes.shape)
up, vu = S.step_codes(codes, torch.ones(codes.shape))
dn, vd = S.step_codes(codes, -torch.ones(codes.shape))
exp_u = torch.where(vu, (up.float() - codes.float()).abs(), (dn.float() - codes.float()).abs()) * s_map
noise = (exp_u ** 2 / 12).sum(1).sqrt()
ratio = ((wq - w) @ proj).norm(dim=1) / noise
hand = torch.tensor([0x38, 0xB8, 0x3F, 0xBF, 0x08, 0x88, 0x01, 0x7E], dtype=torch.int16).to(torch.uint8).view(S.FP8)
hs = S.grid_spacing(hand.view(1, -1), torch.ones(1, 1))[0]
hv = hand.float()
expect = []
for v in hv.tolist():
    above = table[table > v]
    below = table[table < v]
    expect.append(float(above[0] - v) if len(above) and v != 448.0 else float(v - below[-1]))
check("S9 M3g = per-row off-d / grid RMS noise; grid_spacing true at binade edges / negative codes",
      abs(float(ratio.mean()) - st.off_d_vs_grid_mean) <= 1e-4 * max(1.0, float(ratio.mean()))
      and abs(float(ratio.max()) - st.off_d_vs_grid_max) <= 1e-4 * max(1.0, float(ratio.max()))
      and torch.allclose(hs, torch.tensor(expect)), (hs.tolist(), expect, float(ratio.mean()), st.off_d_vs_grid_mean))



# S10 forced winners / S11 none qualifies
codes, scale, d = synth(rows=32, cols=6144)
m_spr = S.select(codes, scale, d, 0.0867)[0]
codes, scale, d = synth(rows=32, cols=6144)
m_b4 = S.select(codes, scale, d, 3.0)[0]
codes, scale, d = synth(rows=32, cols=6144, coherent=True)
m_rtn = S.select(codes, scale, d, 3.2749)[0]
check("S10 forced winners: SPR at 0.0867, B4 at 3 (Gaussian), RTN at 3.2749 (coherent)",
      (m_spr, m_b4, m_rtn) == ("SPR", "B4", "RTN"), (m_spr, m_b4, m_rtn))
codes, scale, d = synth(rows=32, cols=6144, coherent=True)
m_none, out_none, st_none = S.select(codes, scale, d, 12.0)
check("S11 none qualifies (coherent, alpha 12): no method, no codes", m_none is None and out_none is None,
      {k: (v.preserved_fraction, v.along_d_residual, v.along_d_abs) for k, v in st_none.items()})

# S12 RTN on an all-zero block (scale 0) and chosen-code validity
codes, scale, d = synth(rows=256, cols=1024)
codes[:128, :128] = torch.zeros(128, 128).to(S.FP8)
scale[0, 0] = 0.0
rtn = S.rtn_requant(codes, scale, d, 3.0)
m12, out12, _ = S.select(codes, scale, d, 3.0)
valid12 = out12 is None or (not bool(torch.isnan(out12.float()).any()) and bool((out12.float().abs() <= 448).all()))
check("S12 RTN writes no NaN for a zero-scale block; chosen codes valid e4m3, |v| <= 448",
      not bool(torch.isnan(rtn.float()).any()) and bool((rtn.float()[:128, :128] == 0).all()) and valid12, m12)

# S13 coherence readout
codes, scale, d = synth(rows=64, cols=1024, coherent=True)
w = S.dequant(codes, scale)
ref = (w @ d).abs() / w.norm(dim=1)
coh = S.coherence(codes, scale, d)
check("S13 coherence readout = median / p99 / max of |W_i . d| / ||W_i||",
      abs(coh["median"] - float(ref.median())) < 1e-6 and abs(coh["max"] - float(ref.max())) < 1e-6
      and abs(coh["p99"] - float(torch.quantile(ref, 0.99))) < 1e-6, coh)

print()
print("FAILED: " + ", ".join(fails) if fails else "ALL PASS")
sys.exit(1 if fails else 0)

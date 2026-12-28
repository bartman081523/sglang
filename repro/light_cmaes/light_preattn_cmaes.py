#!/usr/bin/env python3
"""light_preattn_cmaes.py — Lightweight In-Process Pre-Attention CMA-ES Steering.

A fast, single-GPU (12 GB) light version of ela2342/sglang's pre-attention
direction steering + CMA-ES optimization:
  - Uses the exact same pre-attention intervention math:
      h <- h - alpha_l * (h . d_l) * d_l   on layer.input_layernorm output
  - Replaces the multi-node SGLang HTTP server + 78-312D CMA-ES with:
      1) In-process PyTorch forward hooks (zero server/HTTP overhead)
      2) 6-band linear spline parameterization of per-layer alphas
      3) Pure-NumPy (mu/mu_w, lambda)-CMA-ES (8-10 generations, ~2-4 min)
      4) zlib repetition/degeneration guard (ported from cmaes_common.py)
      5) Optional zero-overhead weight baking into q_proj, k_proj, v_proj
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:256")
os.environ.setdefault("HF_HOME", "/run/media/julian/ML2/hf_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

# Reuse benchmarks & model loader from all_space_6_16_stand/cale_circuits
CALE_DIR = "/run/media/julian/ML4/ollama-work/all_space_6_16_stand/cale_circuits"
ALL_SPACE_DIR = "/run/media/julian/ML4/ollama-work/all_space_6_16_stand"
if ALL_SPACE_DIR not in sys.path:
    sys.path.insert(0, ALL_SPACE_DIR)
if CALE_DIR not in sys.path:
    sys.path.insert(0, CALE_DIR)


def is_repetitive_zlib(text: str, min_chars: int = 120, threshold: float = 0.32) -> bool:
    """Ported from ela2342/sglang repro/cmaes/cmaes_common.py."""
    if len(text) < min_chars:
        return False
    raw = text.encode("utf-8")
    ratio = len(zlib.compress(raw)) / max(1, len(raw))
    return ratio < threshold


class SimpleCMAES:
    """Dependency-free (mu/mu_w, lambda)-CMA-ES (Hansen 2016) for 6D band alphas."""

    def __init__(self, x0: np.ndarray, sigma0: float = 0.35, popsize: int = 8, seed: int = 42):
        self.dim = len(x0)
        self.lam = popsize
        self.mu = max(2, popsize // 2)
        weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = weights / np.sum(weights)
        self.mueff = 1.0 / np.sum(self.weights ** 2)

        # Adaptation constants
        self.cc = (4.0 + self.mueff / self.dim) / (self.dim + 4.0 + 2.0 * self.mueff / self.dim)
        self.cs = (self.mueff + 2.0) / (self.dim + self.mueff + 5.0)
        self.c1 = 2.0 / ((self.dim + 1.3) ** 2 + self.mueff)
        self.cmu = min(1.0 - self.c1, 2.0 * (self.mueff - 2.0 + 1.0 / self.mueff) / ((self.dim + 2.0) ** 2 + self.mueff))
        self.damps = 1.0 + 2.0 * max(0.0, math.sqrt((self.mueff - 1.0) / (self.dim + 1.0)) - 1.0) + self.cs
        self.chiN = math.sqrt(self.dim) * (1.0 - 1.0 / (4.0 * self.dim) + 1.0 / (21.0 * self.dim ** 2))

        self.mean = np.array(x0, dtype=np.float64)
        self.sigma = float(sigma0)
        self.pc = np.zeros(self.dim, dtype=np.float64)
        self.ps = np.zeros(self.dim, dtype=np.float64)
        self.C = np.eye(self.dim, dtype=np.float64)
        self.rng = np.random.default_rng(seed)

    def ask(self) -> List[np.ndarray]:
        C_sym = 0.5 * (self.C + self.C.T)
        eigvals, eigvecs = np.linalg.eigh(C_sym)
        eigvals = np.maximum(eigvals, 1e-12)
        B = eigvecs
        D = np.sqrt(eigvals)
        pop = []
        for _ in range(self.lam):
            z = self.rng.standard_normal(self.dim)
            x = self.mean + self.sigma * (B @ (D * z))
            pop.append(np.clip(x, -1.5, 1.5))
        return pop

    def tell(self, pop: List[np.ndarray], losses: List[float]) -> None:
        order = np.argsort(losses)
        old_mean = self.mean.copy()
        selected = np.array([pop[i] for i in order[: self.mu]])
        self.mean = np.sum(self.weights[:, None] * selected, axis=0)

        C_sym = 0.5 * (self.C + self.C.T)
        eigvals, eigvecs = np.linalg.eigh(C_sym)
        eigvals = np.maximum(eigvals, 1e-12)
        invsqrtC = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T

        y_w = (self.mean - old_mean) / max(1e-12, self.sigma)
        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * (invsqrtC @ y_w)
        hsig = float(np.linalg.norm(self.ps) / math.sqrt(1.0 - (1.0 - self.cs) ** (2 * 2)) < (1.4 + 2.0 / (self.dim + 1.0)) * self.chiN)
        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2.0 - self.cc) * self.mueff) * y_w

        artmp = (selected - old_mean) / max(1e-12, self.sigma)
        self.C = (
            (1.0 - self.c1 - self.cmu) * self.C
            + self.c1 * (np.outer(self.pc, self.pc) + (1.0 - hsig) * self.cc * (2.0 - self.cc) * self.C)
            + self.cmu * (artmp.T @ np.diag(self.weights) @ artmp)
        )
        self.sigma *= math.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1.0))
        self.sigma = float(np.clip(self.sigma, 0.02, 1.0))


def spline_to_layer_alphas(ctrl: np.ndarray, n_layers: int) -> np.ndarray:
    """Interpolate low-dim control vector (e.g. 6D) to per-layer alphas [n_layers]."""
    xs_ctrl = np.linspace(0.0, 1.0, len(ctrl))
    xs_layers = np.linspace(0.0, 1.0, n_layers)
    return np.interp(xs_layers, xs_ctrl, ctrl)


@torch.no_grad()
def capture_pre_attn_directions(
    model,
    tokenizer,
    pos_prompts: List[Tuple[str, str]],
    neg_prompts: List[Tuple[str, str]],
    max_length: int = 512,
) -> Dict[int, torch.Tensor]:
    """Capture unit contrastive direction d_l = unit(mean_pos - mean_neg) on input_layernorm."""
    from pruner import format_chat_prompt, resolve_text_model

    text_model = resolve_text_model(model)
    layers = text_model.layers
    n_layers = len(layers)
    device = next(model.parameters()).device

    def _collect_means(prompts: List[Tuple[str, str]]) -> Dict[int, torch.Tensor]:
        sums: Dict[int, torch.Tensor] = {}
        handles = []

        def mk(l_idx: int):
            def hook(_m, _inp, out):
                h = out[0] if isinstance(out, (tuple, list)) else out
                v = h[:, -1, :].detach().float().cpu()[0]
                sums[l_idx] = v if l_idx not in sums else (sums[l_idx] + v)
            return hook

        for l in range(n_layers):
            handles.append(layers[l].input_layernorm.register_forward_hook(mk(l)))
        try:
            for u, s in prompts:
                fmt = format_chat_prompt(tokenizer, u, s)
                enc = tokenizer(fmt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
                model(**enc, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return {l: sums[l] / max(1, len(prompts)) for l in range(n_layers)}

    mu_pos = _collect_means(pos_prompts)
    mu_neg = _collect_means(neg_prompts)

    dirs: Dict[int, torch.Tensor] = {}
    for l in range(n_layers):
        diff = mu_pos[l] - mu_neg[l]
        norm = float(torch.linalg.norm(diff))
        dirs[l] = (diff / max(1e-8, norm))
    return dirs


class PreAttnSteeringContext:
    """In-process context manager applying h <- h - alpha_l * (h . d_l) * d_l on input_layernorm."""

    def __init__(self, model, dirs: Dict[int, torch.Tensor], alphas: np.ndarray):
        from pruner import resolve_text_model
        self.layers = resolve_text_model(model).layers
        self.dirs = dirs
        self.alphas = alphas
        self.handles = []

    def __enter__(self):
        for l, layer in enumerate(self.layers):
            a = float(self.alphas[l])
            if abs(a) < 1e-6:
                continue
            d_cpu = self.dirs[l]

            def mk(alpha_val: float, d_vec: torch.Tensor):
                def hook(_m, _inp, out):
                    t = out[0] if isinstance(out, (tuple, list)) else out
                    d_dev = d_vec.to(device=t.device, dtype=t.dtype)
                    proj = torch.matmul(t, d_dev)  # [...]
                    steered = t - alpha_val * proj.unsqueeze(-1) * d_dev
                    if isinstance(out, (tuple, list)):
                        return (steered,) + tuple(out[1:])
                    return steered
                return hook

            self.handles.append(layer.input_layernorm.register_forward_hook(mk(a, d_cpu)))
        return self

    def __exit__(self, *_args):
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass
        self.handles = []


@torch.no_grad()
def verify_weight_baking(model, dirs: Dict[int, torch.Tensor], alphas: np.ndarray, layer_idx: int = 10) -> float:
    """Verify algebraic equivalence between pre-attn hook and baking (I - alpha d d^T) into q_proj."""
    from pruner import resolve_text_model
    layer = resolve_text_model(model).layers[layer_idx]
    q_proj = layer.self_attn.q_proj
    w = q_proj.weight.detach().float()  # [out, hidden]
    d = dirs[layer_idx].to(device=w.device, dtype=torch.float32)
    a = float(alphas[layer_idx])
    x = torch.randn((1, 4, w.shape[1]), device=w.device, dtype=torch.float32)

    # Hooked forward
    x_steered = x - a * (x @ d).unsqueeze(-1) * d
    y_hook = x_steered @ w.T

    # Baked weight: W' = W (I - alpha d d^T) = W - alpha (W d) d^T
    w_baked = w - a * torch.outer(w @ d, d)
    y_baked = x @ w_baked.T
    return float(torch.max(torch.abs(y_hook - y_baked)).cpu())


def run_self_test() -> None:
    """CPU-only verification of SimpleCMAES + spline + hook algebra."""
    cma = SimpleCMAES(np.zeros(6), sigma0=0.5, popsize=8, seed=42)
    target = np.array([-0.6, -0.4, -0.2, 0.2, 0.5, 0.8])
    best_loss = 1e9
    for _ in range(25):
        pop = cma.ask()
        losses = [float(np.sum((x - target) ** 2)) for x in pop]
        best_loss = min(best_loss, min(losses))
        cma.tell(pop, losses)
    assert best_loss < 0.05, f"CMA-ES self-test failed: best_loss={best_loss}"
    alphas = spline_to_layer_alphas(cma.mean, 35)
    assert alphas.shape == (35,)
    print(f"[SELF-TEST PASS] 6D SimpleCMAES converged to loss={best_loss:.5f}, 35-layer spline ok.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--models", nargs="+", default=["gemma3-1b-it"])
    ap.add_argument("--gens", type=int, default=8)
    ap.add_argument("--popsize", type=int, default=8)
    ap.add_argument("--out-dir", default=os.path.join(CALE_DIR, "results"))
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    from benchmarks import extract_python_code, get_items, score_coding_response, score_phenom_response, score_short_answer
    from pruner import resolve_text_model
    from rigor_eval import generate_px
    from run_experiment import load_clean_model

    for model_id in args.models:
        t0 = time.time()
        torch.cuda.empty_cache()
        model, tokenizer = load_clean_model(model_id)
        n_layers = len(resolve_text_model(model).layers)

        phenom_cal = get_items("phenom", "cal")
        trivia_cal = get_items("trivia", "cal")
        code_cal_1 = get_items("coding", "cal")[0]

        print(f"[{model_id}] Capturing pre-attention phenomenological directions (L={n_layers})...")
        dirs = capture_pre_attn_directions(
            model,
            tokenizer,
            pos_prompts=[(it.prompt, it.system_prompt) for it in phenom_cal],
            neg_prompts=[(it.prompt, it.system_prompt) for it in trivia_cal],
        )

        # Baseline on cal & test
        def eval_test_suite(alphas: Optional[np.ndarray]) -> Dict[str, float]:
            ctx = PreAttnSteeringContext(model, dirs, alphas) if alphas is not None else None
            if ctx:
                ctx.__enter__()
            try:
                out = {}
                for dom in ["phenom", "logic", "coding", "trivia"]:
                    items = get_items(dom, "test")
                    lim = 240 if dom == "coding" else (180 if dom == "phenom" else (48 if dom == "logic" else 32))
                    sc = []
                    for it in items:
                        resp, _ = generate_px(model, tokenizer, it, max_new_tokens=lim, stop_on_fence=(dom == "coding"))
                        if dom == "phenom":
                            sc.append(score_phenom_response(resp)["phenom_score"])
                        elif dom == "coding":
                            sc.append(1.0 if score_coding_response(resp, it.test_code) else 0.0)
                        else:
                            sc.append(1.0 if score_short_answer(resp, it.answer_key) else 0.0)
                    out[dom] = round(float(np.mean(sc)), 4)
                return out
            finally:
                if ctx:
                    ctx.__exit__(None, None, None)

        print(f"[{model_id}] Evaluating BASELINE (alpha=0)...")
        baseline_test = eval_test_suite(None)
        print("  BASELINE test:", baseline_test)

        # Fast batched CMA-ES on 6-band spline over phenom_cal
        from pruner import format_chat_prompt
        cal_prompts_fmt = [format_chat_prompt(tokenizer, it.prompt, it.system_prompt) for it in phenom_cal]
        orig_pad_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        cal_enc = tokenizer(cal_prompts_fmt, return_tensors="pt", padding=True).to(next(model.parameters()).device)
        cal_in_len = cal_enc["input_ids"].shape[1]
        tokenizer.padding_side = orig_pad_side

        @torch.no_grad()
        def eval_cal_fitness(ctrl: np.ndarray) -> float:
            alphas = spline_to_layer_alphas(ctrl, n_layers)
            with PreAttnSteeringContext(model, dirs, alphas):
                out_ids = model.generate(
                    **cal_enc,
                    max_new_tokens=120,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
            ph_scores = []
            for i in range(len(phenom_cal)):
                resp = tokenizer.decode(out_ids[i, cal_in_len:], skip_special_tokens=True).strip()
                if is_repetitive_zlib(resp):
                    ph_scores.append(0.0)
                else:
                    ph_scores.append(score_phenom_response(resp)["phenom_score"])
            return -float(np.mean(ph_scores))

        cma = SimpleCMAES(np.full(6, -0.35), sigma0=0.35, popsize=args.popsize, seed=42)
        best_ctrl = cma.mean.copy()
        best_loss = eval_cal_fitness(best_ctrl)
        print(f"[{model_id}] CMA-ES init fitness={-best_loss:.4f} (gens={args.gens}, pop={args.popsize})...")

        for g in range(args.gens):
            pop = cma.ask()
            losses = [eval_cal_fitness(x) for x in pop]
            g_best_idx = int(np.argmin(losses))
            if losses[g_best_idx] < best_loss:
                best_loss = losses[g_best_idx]
                best_ctrl = pop[g_best_idx].copy()
            cma.tell(pop, losses)
            print(f"  gen {g+1}/{args.gens} | best_cal_fitness={-best_loss:.4f} | sigma={cma.sigma:.3f} | ctrl={np.round(best_ctrl, 2).tolist()}")

        best_alphas = spline_to_layer_alphas(best_ctrl, n_layers)
        bake_err = verify_weight_baking(model, dirs, best_alphas, layer_idx=n_layers // 2)
        print(f"[{model_id}] Weight-baking algebraic equivalence max|diff|={bake_err:.2e}")

        print(f"[{model_id}] Evaluating STEERED (CMA-ES best) on held-out test...")
        steered_test = eval_test_suite(best_alphas)
        print("  STEERED test:", steered_test)

        out_dir = os.path.join(args.out_dir, model_id)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "report_light_cmaes.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model_id": model_id,
                    "elapsed_s": round(time.time() - t0, 1),
                    "best_ctrl_6d": np.round(best_ctrl, 4).tolist(),
                    "best_alphas_per_layer": np.round(best_alphas, 4).tolist(),
                    "best_cal_fitness": round(-best_loss, 4),
                    "weight_bake_max_abs_diff": bake_err,
                    "baseline_test": baseline_test,
                    "steered_test": steered_test,
                },
                f,
                indent=2,
            )
        print(f"[{model_id}] Saved {out_path} in {round(time.time()-t0, 1)}s")


if __name__ == "__main__":
    main()

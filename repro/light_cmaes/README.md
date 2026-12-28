# Light Pre-Attention CMA-ES Steering (`repro/light_cmaes/`)

A lightweight, single-GPU (12 GB) adaptation of `ela2342/sglang`'s pre-attention direction steering and CMA-ES optimization for **Gemma 3** and **Gemma 4**.

## What Was Simplified (vs. Full `repro/cmaes/`)
- **In-Process PyTorch Hooks:** Replaces the multi-node SGLang HTTP server, CUDA-graph buffer registry, and `/tmp/intervention_control.json` hot-reload with direct `input_layernorm` forward hooks (`h <- h - alpha_l * (h . d_l) * d_l`).
- **6D Spline Parameterization + Pure-NumPy CMA-ES:** Compresses 26–78 per-layer strengths into 6 smooth control points (`SimpleCMAES`, `popsize=8`, `gens=6..8`), converging in minutes instead of hours.
- **Same Safeguards & Baking Equivalence:** Preserves `zlib` repetition checks (`is_repetitive_zlib`) and verifies exact algebraic weight-baking equivalence (`W' = W (I - alpha d d^T)`) on `q_proj`.

## Quick Start
```bash
python repro/light_cmaes/light_preattn_cmaes.py --self-test
python repro/light_cmaes/light_preattn_cmaes.py --models gemma3-1b-it gemma4-e2b-it --gens 6 --popsize 6
```

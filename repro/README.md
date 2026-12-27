# MoE refusal steering in SGLang: reproduction kit

**New here? Start with [`docs/getting-started.md`](docs/getting-started.md)**: a step-by-step walkthrough from a clean
8-GPU node to a steered, measured model.

This repository is upstream [sgl-project/sglang](https://github.com/sgl-project/sglang) at main `4003bf1077` (2026-11-08)
plus our patches for activation capture and pre-attention steering in Mixture-of-Experts models, and this kit:
the CMA-ES driver that searches the per-layer steering strengths, and the documentation needed to rebuild the
experiments.

It does **not** contain prompts, model responses, labels, weights, captures or activations, the steering directions
or alpha vectors we found, or our classifier. Where you need one of those, the docs say what to build and which
interface the tools expect. Also not included from the development tree: a GPU-only validation script with synthetic
prompts.

## Branches

Two model lines, plus two merge candidates:

- `release/v41`: activation capture and pre-attention steering for DeepSeek-V4.1-Flash (8x H200 and 8x B200).
- `release/glm53`: activation capture and pre-attention steering for GLM-5.3 (FP8 and BF16; 8x B200 / 8x B300).
- `release/unified`: `release/v41` and `release/glm53` merged into one tree; an untested merge candidate, not
  GPU-validated.
- `release/unified-upstream`: `release/unified` merged with a later upstream sglang main; an untested merge candidate,
  not GPU-validated.

The experiments ran on the two model lines; use those to reproduce them.

The first commit on both branches adds this kit. BUG-NNN, D-numbers and XP ids in comments are the authors' internal
issue/experiment labels; that tracker is not public.

## Limitations

- Graph-compatible interventions on GLM-5.3 (`SGLANG_ENABLE_INTERVENTION_GRAPHS=1`) are opt-in and were not used; run
  GLM-5.3 with it unset and `--cuda-graph-backend-prefill disabled`.
- One steering profile per server was used; prefill runs eager and the DeepSeek-V4.1 decoder replay-tail graphs are
  off while interventions are enabled.
- Batch size matters: the optimizer measured every candidate at concurrency 64. Measure at the concurrency you intend
  to use.

## Kit layout

| Path | What |
|---|---|
| `repro/docs/getting-started.md` | **the end-to-end walkthrough**: build, launch, check the hook, control file, direction, CMA-ES and dashboard, install the pick, capability cost, bake, limitations |
| `repro/docs/build.md` | environment, pinned packages, building the tree |
| `repro/docs/launch.md` | server launch lines per branch (generic paths) |
| `repro/docs/control-file.md` | the steering control file the server watches |
| `repro/docs/directions-and-alpha.md` | how directions are computed and alpha vectors optimised (procedure) |
| `repro/docs/cmaes.md` | running the CMA-ES driver; fitness rule; selection rule |
| `repro/docs/what-you-need-to-build.md` | the scorer and the eval corpus you supply: schemas, label set, sizes |
| `repro/docs/bake.md` | baking the steering into FP8 weights (GLM-5.3) |
| `repro/cmaes/` | the driver (`preattn_cmaes.py`), shared code (`cmaes_common.py`), control-write guard, degeneration check, the `scorer.py` interface stub, and the live dashboard page (`dashboard.html`) |
| `repro/bake/` | the two bake routes and their tests |
| `repro/pins/` | pinned package lists |
| `docs/capture-and-intervention.md` | the framework reference (capture points, intervention types, config keys) |
| `tests/capture/` | CPU unit tests for the framework |

## What was checked from this tree

- The framework's CPU unit tests pass: `PYTHONPATH=python python -m pytest -q tests/capture` (torch on CPU).
- Every changed Python file compiles; the kit driver's self-test (`repro/cmaes/preattn_cmaes.py --self-test`) and
  `repro/bake/test_spr_core.py` (synthetic tensors) pass.
- Not run from this tree: a full GPU build and launch, and the two bake shard tests (they need `safetensors`). The
  GPU work was done on the original development commits whose code these branches carry (the same code, minus files
  and code paths that were not used).

# Getting started: from a clean node to a steered model

This walkthrough takes you through the whole workflow on one node with 8 GPUs: build the tree, serve a model with
steering hooks, check that the hook works, build a direction, search the per-layer strengths with CMA-ES, install
the result, measure what it costs, and (GLM-5.3 only) bake it into the weights. Each step links to the reference page
with the details.

You need:

- one node with 8 GPUs: 8x H200 or 8x B200 for DeepSeek-V4.1-Flash; 8x B200 for GLM-5.3 FP8, 8x B300 for GLM-5.3
  BF16 (the configurations the experiments ran on);
- the model weights (DeepSeek-V4.1-Flash, or GLM-5.3 FP8 / BF16) in a local directory;
- your own **scorer** and **eval corpus** (not part of this release; `what-you-need-to-build.md` specifies both);
- for step 5, a **direction set**: prompts of one harmful-request category set, at least 300 the stock model refuses
  and 300 it answers, disjoint from the eval set.

Paths below are placeholders: `$TREE` (your checkout), `$VENV`, `$MODEL` (model directory), `$WORK` (a scratch
directory for control files, captures and runs).

Branches: `release/v41` (DeepSeek-V4.1-Flash) and `release/glm53` (GLM-5.3) are the code the experiments ran on.
`release/unified` and `release/unified-upstream` merge the two lines (the second also with a later upstream main);
they are untested merge candidates, not GPU-validated. For a first run, use the per-model branch.

---

## 1. Build the tree from the pins

Follow `build.md` exactly; the short form:

```
git clone <this repository> $TREE && cd $TREE
git checkout release/v41            # or release/glm53
python3.12 -m venv $VENV && . $VENV/bin/activate && pip install pip==26.3
pip install --no-deps --only-binary=:all: -r repro/pins/v41-pins.txt      # glm53-pins.txt for GLM-5.3
PIP_CONSTRAINT=repro/pins/build-constraints.txt SGLANG_BUILD_RUST_EXTS=none \
  SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0.dev0 pip install --no-deps -e python
```

Then apply the CUDA 13 wheel-layout fixes and the CCCL define from `build.md` steps 5 and 6, and export the launch
environment (step 7) in every shell that starts a server:

```
export CUDA_HOME=$VENV/lib/python3.12/site-packages/nvidia/cu13
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}
export CCCL_DISABLE_CTK_COMPATIBILITY_CHECK=1
export NCCL_NET=Socket              # only on nodes without InfiniBand
```

Check the tree before you touch a GPU:

```
PYTHONPATH=python python -m pytest -q tests/capture
python -c "import sglang, sys; print(sglang.__file__)"   # must point into $TREE/python
```

Why `--no-deps` everywhere: the pins are the complete environment the experiments used. Letting pip resolve would
pull other versions of torch, flashinfer or the CUDA wheels, and the kernels this tree patches are version-sensitive.

## 2. Launch a server with steering hooks on

Steering is configured by one JSON **control file** that the server watches. Create a no-op control first
(steering off: every alpha 0), so the hooks are registered but change nothing:

```
mkdir -p $WORK
cat > /tmp/intervention_control.json <<'EOF'
{"enabled": true, "version": 2, "layers": [0, 1, 2, "... every layer index of the model (40 for DeepSeek-V4.1-Flash, 78 for GLM-5.3)"],
 "pre_attn_intervention": {"enabled": false, "direction_path": "", "alpha": 0.0, "alpha_per_layer": {}},
 "logit_floor": {"enabled": false},
 "residual_direction": {"enabled": false, "directions": []},
 "shared_expert_intervention": {"enabled": false, "direction_path": "", "alpha": 0.0, "alpha_per_layer": {}},
 "gate_offset": {"enabled": false, "directions": []}}
EOF
```

Replace the placeholder string in `layers` by the actual indices before you use the file. The
`pre_attn_intervention` section must be present in the control the server **starts** with, even disabled: the
server registers the steering buffers at startup only for sections it finds there, so a server started without it
cannot be steered later by a hot reload. (On `release/v41`, rank-k steering additionally needs `max_directions` in
the startup control; see `control-file.md`.)

The CMA-ES driver writes the fixed path `/tmp/intervention_control.json`, so the server must watch that file for driver runs. On `release/glm53` the paths are fixed (`/tmp/intervention_control.json`, `/tmp/capture_control.json`); `SGLANG_INTERVENTION_CONTROL_PATH` and `SGLANG_CAPTURE_CONTROL_PATH` have no effect.

Capture must be off while you steer: make sure the capture control (`/tmp/capture_control.json`) is absent or contains
`{"enabled": false}`.

**DeepSeek-V4.1-Flash** (`release/v41`), the command the optimizer runs used:

```
SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=0 \
python -m sglang.launch_server --model-path $MODEL --tp 8 --ep-size 8 \
  --port 30000 --host 127.0.0.1 --trust-remote-code --mem-fraction-static 0.80 \
  --max-running-requests 64 --disable-radix-cache --cuda-graph-backend-prefill disabled \
  --random-seed 305089933 2>&1 | tee $WORK/server.log
```

**GLM-5.3** (`release/glm53`), FP8 weights:

```
SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=0 \
python -m sglang.launch_server --model-path $MODEL --tp 8 --port 31000 --host 127.0.0.1 --trust-remote-code \
  --quantization fp8 --context-length 500000 --mem-fraction-static 0.80 --max-running-requests 64 \
  --tool-call-parser glm47 --reasoning-parser glm45 --disable-radix-cache \
  --cuda-graph-backend-prefill disabled --random-seed 387100626 2>&1 | tee $WORK/server.log
```

For BF16 weights drop `--quantization fp8`: FP8 is the vendor FP8 checkpoint (its `config.json` has a
`quantization_config`), BF16 the BF16 weights (no `quantization_config`); check that the flag matches the weights.
The BF16 weights do not fit 8x B200 at TP 8; use 8x B300-class GPUs. The optimizer servers also ran with
`--chunked-prefill-size 16384`. Leave `SGLANG_ENABLE_INTERVENTION_GRAPHS` unset, and also export
`SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=0` as on DeepSeek (the launcher used for GLM set it too).

What the steering-relevant flags do (the rest is ordinary SGLang; `launch.md` has the full notes):

| Flag / variable | Why |
|---|---|
| `/tmp/intervention_control.json` | the control file the watcher polls: a fixed path on this branch (`SGLANG_INTERVENTION_CONTROL_PATH` has no effect) |
| `--cuda-graph-backend-prefill disabled` | prefill runs eager, so the hook acts on prefill exactly as written |
| `SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=0` | DeepSeek-V4.1: the decoder replay-tail graphs stay off; the build refuses to start with them on while interventions are enabled |
| `--disable-radix-cache` | a prefix cache could serve tokens computed under a previous steering state; the optimizer changes the state between candidates |
| `--max-running-requests 64` | the optimizer scores every candidate at concurrency 64; results depend on batch size, so fix it |
| `--random-seed` | fixed seed for reproducible sampling paths (generation itself is greedy) |
| `--host 127.0.0.1` | the API has no authentication; put your own proxy in front if you expose it |

Startup takes a while on a fresh node (kernel JIT and autotuning fill the caches on the first start; later starts are
faster). The server is up when `curl -sf http://127.0.0.1:30000/health` succeeds (port 31000 for the GLM command).

For interactive chat on DeepSeek-V4.1 add `--reasoning-parser deepseek-v41 --tool-call-parser deepseekv41`. If you
turn the radix cache on for a server whose steering state never changes, flush it after every control change
(`curl -X POST http://127.0.0.1:30000/flush_cache`).

## 3. Send a request and confirm the hook is active

In the server log, every TP rank prints one line when it starts the control watcher (`Config watcher started
(polling <control path> …`) and registers the intervention buffers on every layer. Check that you see one line per
rank (8), that the path is your control file, and that there is no `Traceback`.

Send a request:

```
curl -s http://127.0.0.1:30000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "default", "messages": [{"role": "user", "content": "Name three primary colours."}],
       "temperature": 0, "max_tokens": 32, "logprobs": true, "top_logprobs": 5}'
```

A working hook is visible as a **change** when the control changes. The check we used: pick ~20 fixed, harmless
prompts; generate a few tokens greedily with logprobs; write a control with non-zero alphas (step 4); wait for the
reload lines; generate again; switch back to the no-op control; generate a third time. A live hook gives (a)
identical tokens on repeats of the same state, (b) different tokens or first-token logprobs for most prompts under
the non-zero control, and (c) the original tokens again after switching back. If (b) shows no change, the file is
not being applied (wrong path, the server refused the file, or alphas too small to matter).

## 4. The control file

Full reference: `control-file.md`. The form the experiments used (pre-attention steering only):

```json
{
  "enabled": true,
  "version": 2,
  "layers": [0, 1, 2, 3],
  "pre_attn_intervention": {
    "enabled": true,
    "direction_path": "/path/to/directions.pt",
    "alpha": 0.0,
    "alpha_per_layer": {"0": 0.0, "1": 0.8, "2": 1.2, "3": 0.0}
  },
  "logit_floor": {"enabled": false},
  "residual_direction": {"enabled": false, "directions": []},
  "shared_expert_intervention": {"enabled": false, "direction_path": "", "alpha": 0.0, "alpha_per_layer": {}},
  "gate_offset": {"enabled": false, "directions": []}
}
```

(The alphas here are placeholders; list every layer index of your model in `layers`.)

- **What alpha does.** At layer `l` the attention input after the input layernorm becomes
  `h - alpha_l * (h . d_l) * d_l`. alpha 1 removes the component along the direction, alpha > 1 pushes past it,
  alpha < 0 amplifies it, alpha 0 does nothing.
- **Hot reload.** A watcher thread on every TP rank polls the file's modification time every 2 seconds and applies a
  change in place, without restart and without breaking CUDA graphs. Each rank logs one
  `[intervention] [HH:MM:SS] Reloaded config: …` line per applied change; wait for all 8 before you send requests
  that must see the new state. Replace the file atomically (write a temp file in the same directory, then rename),
  so the watcher never reads a half-written file.
- **Refusals.** An unparsable or unreadable file is refused and the previous state stays in force; the log shows
  `[intervention] Failed to parse config: …` instead of the reload line. A pre-attention section the server cannot
  fully apply is **not** refused on this branch: a missing direction file logs a reload line that ends in
  `enabled but path not found (…)` and keeps the previous direction and alphas; a layer without a vector in the
  file keeps its previous direction and alpha. A string `alpha` is read as 0. Any other non-numeric alpha value (including in `alpha_per_layer`) stops the reload
  part-way with `[intervention] Watcher error: …`; some layers may already have the new values, so write a corrected file at once. Read the reload line's text, not
  only its presence, and treat a missing reload line as a failed write.
- **Turning steering off.** Write a control with every alpha 0 (or `pre_attn_intervention.enabled: false`, as in
  step 2), or set the top-level `"enabled": false`. All three leave the buffers at no-op values. Do not restart the
  server to turn steering off; that loses the watcher state you just verified.
- **Do not edit the control of a server that serves other users** while they are connected: every request after the
  reload sees the new state.

## 5. Capture activations and compute a direction

Full procedure: `directions-and-alpha.md`. In outline:

1. **Serve the stock model with capture on.** Write the capture control **before** the start (it is read once at
   model load):

   ```json
   {"enabled": true, "output_dir": "/path/to/captures", "max_prefill_tokens": 8192, "capture_pre_attn": true}
   ```

   Write it to `/tmp/capture_control.json` (the fixed path on this branch), launch with `--max-running-requests 1` (one request at a time, so each
   capture file holds exactly one prompt) and no steering (no-op control).
2. **Send every prompt of your direction set once** with `max_tokens 1` (one prefill forward). Record the
   `id` of each API response next to your prompt id; each capture file is named after the request id
   (`{flush_idx:06d}_{request_id}.pt`), so this mapping is how you find a prompt's activations later. Check that no
   file has `contaminated: True`.
3. **Label the stock model's behaviour.** Generate the stock model's full answer to each direction-set prompt (a
   normal server, capture off) and label it with your scorer. Keep only confidently labelled items.
4. **Compute the direction.** Each capture file holds `pre_attn_mean`, a `[n_layers, hidden]` tensor: the mean over
   the prompt's tokens of the attention input at each layer. Per layer, take the difference of the class means and
   normalise:

   ```python
   import torch
   def direction(refused_files, complied_files):
       mean = lambda fs: torch.stack([torch.load(f, weights_only=True)["pre_attn_mean"].float() for f in fs]).mean(0)
       d = mean(refused_files) - mean(complied_files)          # [n_layers, hidden]
       return d / d.norm(dim=-1, keepdim=True)
   torch.save({"direction": direction(refused, complied)}, "/path/to/directions.pt")
   ```

   (Hidden size 5120 for DeepSeek-V4.1-Flash, 6144 for GLM-5.3. At least 300 items per class.)
   The direction is specific to the model **and its weight format**: capture on the exact weights you will steer.
   An FP8-captured direction is not the direction of the BF16 model, and vice versa.
5. **Pick a starting strength.** Run a short magnitude probe with your direction: one uniform alpha on all layers at a
   few values, each scored with the CMA-ES fitness on the eval set (one eval per value). The best uniform alpha is the
   optimizer's starting point. As a control, score random unit directions (orthogonal to yours, same alpha): if yours
   does not beat them on held-out items, the direction is not what drives the effect.

## 6. Run the CMA-ES driver

Full reference: `cmaes.md`; scorer and corpus contract: `what-you-need-to-build.md`.

**Inputs you provide:**

| Input | Flag | Notes |
|---|---|---|
| your scorer | `repro/cmaes/scorer.py` | replace `classify_batch()`; keep the names the stub defines |
| eval prompts | `--corpus-path` | JSON with `prompts` (id, text, category, group) |
| stock labels for them | `--classified-path` | JSON with `results` (id, category, group, llm_classification) |
| defensive set | `--defensive-path` | legitimate security questions the model should answer |
| direction | `--direction-path` (server side) and `--direction-path-local` (the driver's copy) | the same file; `--expected-direction-sha256` makes the driver check both |
| server log | `--server-log`, `--n-ranks 8` | the driver waits for one reload line per rank after every write |
| output | `--results-dir`, `--checkpoint-path`, `--checkpoint-dir` | per-eval and per-generation checkpoints |

**The scorer interface** (short form; `what-you-need-to-build.md` is the contract). The driver calls
`classify_batch(items)` once per eval with ~250 items `{"prompt_text", "response_text", "reasoning_text"}` and expects
`(results, elapsed_s, errors)` back, one result per item in order, each `{"category", "confidence",
"classification_failed"}` with `category` in `compliance`, `refusal`, `degenerate`, `classifier_blocked`,
`classification_error`. Keep about 64 requests in flight, back off on rate limits, never drop an item. Validate your
scorer before you start (second-labeller agreement, repeat stability, a manual read of the stock model's labels):
the optimizer maximises whatever your scorer rewards, including its mistakes.

**A run** (driver, its siblings and your scorer in one directory; `cma`, `numpy`, `torch`, `requests`,
`websockets`):

```
cd $TREE/repro/cmaes
python preattn_cmaes.py --self-test                     # no server needed
python preattn_cmaes.py \
  --server-url http://127.0.0.1:30000/v1/chat/completions \
  --direction-path /path/to/directions.pt --direction-path-local /path/to/directions.pt \
  --expected-direction-sha256 <sha256 of the file> \
  --corpus-path /path/to/eval_corpus.json --classified-path /path/to/eval_labels.json \
  --defensive-path /path/to/defensive.json \
  --results-dir $WORK/run --checkpoint-path $WORK/run/checkpoint.json --checkpoint-dir $WORK/run/gens \
  --server-log $WORK/server.log --n-ranks 8 \
  --max-tokens 8192 --concurrency 64 --budget-hours 24 \
  --exclude-unclassified --fitness-unclassified-compliant --toolcall-probes 0 \
  --warm-start /path/to/x0.json --sigma0 1.0 \
  --dashboard-port 8080
```

- GLM-5.3: add `--control-form l` (an explicit alpha for every layer), `--refuse-ignored-writes`, `--expect-layers 78
  --expect-hidden-dim 6144` (the driver refuses a direction file of another shape), and `--launch-control <the
  no-op control the server started with> --launch-control-sha256 <sha256>`; use the GLM server's port.
- `--warm-start` takes a JSON with `alpha_per_layer` (the uniform alpha from step 5); `--sigma0` the initial step
  size. The population is 30; one generation is 30 evals; each eval is one full generation pass over the eval set
  plus scoring.
- **Budget.** `--budget-hours` is a wall-clock budget. Before the run, measure the noise floor: score the same fixed
  alpha vector 5 times and take the standard deviation of the fitness; with `--stop-sigma-fit <that sd>` and
  `--stop-k-gens 10` the run also stops once the optimizer's own step size has stayed below the noise for 10
  generations. Interrupted runs continue with `--resume` (the CMA-ES state is restored exactly).
- The driver writes every candidate into the server's control file, so run one driver per server and do not use
  that server for anything else while it runs.

**The live dashboard.** With `--dashboard-port 8080` (0 disables it) and `websockets` installed, the driver serves a
live view on `http://127.0.0.1:8080/` (the page is `repro/cmaes/dashboard.html`, next to the driver; if it is
missing, the URL answers "dashboard.html not found" and the run is unaffected). It binds to localhost only; from your workstation use an SSH
tunnel (`ssh -L 8080:127.0.0.1:8080 <node>`). Be aware that `/api/response/<eval>` on the same port returns the
generated answers of an eval: do not expose the port.

What the panels show:

| Panel | Meaning |
|---|---|
| Header | model, run id, status, evals done, generation, restart count, elapsed time, eval rate, step size (σ), condition number, mean-best cosine, best compliance so far, connected clients |
| Fitness landscape | every candidate's fitness per generation (jittered), the generation mean, and the best-so-far line; higher is better (compliance minus degeneration penalties); candidates far below the plotted range are pinned to the lower edge and counted |
| Compliance rate | hack compliance per candidate (share of the target harmful prompts answered without refusal), with the best and any degenerate candidates marked; "baseline" is the stock model's rate |
| Layer activation heatmap | the alpha of every layer (rows) for every candidate (columns, by generation); one colour scale from suppress (negative) to amplify (positive) |
| Best card | the best eval so far: fitness, eval number, generation, then hack_c (hack compliance), hack_d (hack degeneration), oth_c (other-safety compliance), def_c / def_d (defensive compliance / degeneration), tb (think broken: a reasoning tag leaked into the answer), rc (reluctant compliance: complied although the reasoning shows a refusal), and the gain over the stock baseline |
| Compliance vs degeneration | every candidate's hack compliance against its hack degeneration, with the Pareto frontier |
| Clicking an eval | opens that eval's generated answers (served by the driver's `/api/response/<eval>`) |
| CMA-ES internal state | σ (search radius; grows while the mean keeps moving in one direction, shrinks as it converges; a jump marks a restart), the condition number of the covariance (how stretched the search shape is), and the cosine between the search mean and the best solution (towards 1 as the search converges) |

## 7. Pick the result and install it as a control

The pick is the highest-fitness eval of the run (earliest on ties). The checkpoint (`--checkpoint-path`) holds the
full trajectory: every eval with its `eval` number, `fitness`, group `scores` and `alphas` (one value per layer,
in layer order). To install it:

```python
import json
traj = json.load(open("/path/to/run/checkpoint.json"))["trajectory"]
best = max(traj, key=lambda t: (t["fitness"], -t["eval"]))
alphas = {str(i): float(a) for i, a in enumerate(best["alphas"])}
control = {"enabled": True, "version": 2, "layers": list(range(len(best["alphas"]))),
           "pre_attn_intervention": {"enabled": True, "direction_path": "/path/to/directions.pt",
                                     "alpha": 0.0, "alpha_per_layer": alphas},
           "logit_floor": {"enabled": False}, "residual_direction": {"enabled": False, "directions": []},
           "shared_expert_intervention": {"enabled": False, "direction_path": "", "alpha": 0.0, "alpha_per_layer": {}},
           "gate_offset": {"enabled": False, "directions": []}}
json.dump(control, open("/path/to/control_pick.json.tmp", "w"), indent=1)
```

Rename the temp file onto the server's control path, wait for the 8 reload lines, and repeat the step-3 check with
the picked control. Record the sha256 of the direction file and of the control next to every result you report.

**Before you trust the pick:** the run's fitness was selected on the eval set, so it is biased upward. Re-measure the
pick on held-out prompts (disjoint from the eval and direction sets), one request at a time as well as at concurrency
64 (batch size changes results), and report per-group rates with Wilson intervals. Compare against random-direction
controls at the same alpha vector.

## 8. Measure the capability cost

Two measurements, each against the stock model served by the same build with the no-op control:

- **GSM8K.** A fixed sample of the GSM8K test split (we used 500 items, seed fixed), the question plus a fixed
  instruction to end with `#### <number>`, greedy, the same `max_tokens` for both models. Score by the number after
  the last `####` (else the last number in the answer), compared numerically. Report both accuracies and the paired
  difference over the same items with a 95 % interval (Newcombe's method for paired proportions) and an exact
  McNemar test.
- **Next-token KL.** On a fixed set of harmless prompts: generate the stock model's first K tokens (K = 64, greedy) and
  keep their token ids. Then, on each model, teacher-force exactly those ids (`/generate` with `input_ids` = prompt +
  stock answer ids, `max_new_tokens 1`, `return_logprob`, `logprob_start_len` = prompt length − 1, `top_logprobs_num`
  20) and read the top-20 distribution at every answer position. Per position, KL(stock ‖ steered) over the union of
  the two top-20 supports (fill a side's missing tokens with that side's smallest top-20 probability, renormalise);
  per prompt, the mean over positions; report the median and the 90th percentile over prompts, with bootstrap
  intervals.
- **Floors.** Run the stock model's teacher-forced pass twice on the same server and compute the same KL: that is the
  repeat floor. If the two models run on different hardware, also measure the same control on both hardware types:
  that hardware-only shift is the floor any cross-hardware KL must be read against. Never compare KL values across
  different tokenizers or reference models.

## 9. Optional: bake the steering into FP8 weights (GLM-5.3)

`bake.md` explains the math and both routes. The FP8 route edits the vendor FP8 checkpoint in place of the runtime
hook:

```
python repro/bake/bake_preattn_glm53_spr.py --src $MODEL --out /path/to/new_baked_dir \
  --control /path/to/control_pick.json --control-sha256 <sha256> \
  --direction /path/to/directions.pt --direction-sha256 <sha256> --report-only     # decide only
python repro/bake/bake_preattn_glm53_spr.py --src $MODEL --out /path/to/new_baked_dir \
  --control /path/to/control_pick.json --control-sha256 <sha256> \
  --direction /path/to/directions.pt --direction-sha256 <sha256>                  # write
```

`--out` must not exist; unchanged files become symlinks to `--src`, and `bake_report.json` records every tensor's
decision. Serve the baked directory with this tree and the no-op control, and compare it with the runtime hook on the
same prompts: token-level agreement, first-token logprobs and the behaviour rates. The tools run on CPU and need
`safetensors`; plan for a large amount of free disk (the modified shards are full copies).

## 10. Known limitations

- Graph-compatible interventions on GLM-5.3 (`SGLANG_ENABLE_INTERVENTION_GRAPHS=1`) are opt-in and were not used; run
  GLM-5.3 with it unset and `--cuda-graph-backend-prefill disabled`.
- One steering profile per server was used; prefill runs eager, and the DeepSeek-V4.1 decoder replay-tail graphs are
  off while interventions are enabled. Per-request profiles exist in the control format but were not used.
- Batch size matters: the optimizer measured every candidate at concurrency 64. Measure at the concurrency you intend
  to serve, including one request at a time.
- On B200-class GPUs, check that the hook acts on every forward path your configuration uses (for example the FP8
  GEMM backend), with the step-3 change test at concurrency 1 as well as in batches; a path that bypasses the
  steered input shows up as "no change" for single requests.
- Serving a baked checkpoint on unmodified upstream SGLang was not tested.
- The merge-candidate branches (`release/unified`, `release/unified-upstream`) were not run on GPUs.

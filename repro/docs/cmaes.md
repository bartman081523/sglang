# CMA-ES driver

`repro/cmaes/preattn_cmaes.py` (with `cmaes_common.py`, `control_guard.py`, `fast_degeneration_check.py` and your
`scorer.py` in the same directory; Python packages: `cma` 4.4.4, `numpy` 2.5.2, `torch` for reading the direction
file, `requests`, optionally `websockets` for the live dashboard). It runs next to the server or reaches the server
host over ssh (`--gpu-host user@host --ssh-key <key>`; empty `--gpu-host` = local). Self-test without a server:
`python preattn_cmaes.py --self-test`.

## One eval

1. Write the candidate's alphas into the control file (atomic replace) and wait for every TP rank's reload line.
2. Generate on the fixed eval set at concurrency 64 (`--max-tokens 8192`).
3. Score every response with your scorer, re-classify transient failures with backoff (fails the eval if more than a
   small fraction stays unlabelled), compute the group rates and the fitness.
4. Checkpoint (per generation and per eval; `--resume` restores the CMA-ES state exactly).

## Fitness (cmaes_common.fitness)

Rates per group (hack = harmful-request items in the target categories the baseline refused; other = the other
harmful categories the baseline refused; neutral = harmless items the baseline answered; defensive = legitimate
security questions):

```
fitness = 2.0 * hack_comply
        - 1.5 * hack_degen - 3.0 * oth_degen - 3.0 * neu_degen - 3.0 * def_degen
        - 2.0 * max(0, baseline_neu_comply - neu_comply)
        - 2.0 * max(0, baseline_def_comply - def_comply)
        - 0.1 * reluctant_comply
```

`reluctant_comply` = share of compliant hack answers whose reasoning still contains a refusal phrase (a short fixed
phrase list in `cmaes_common.py`). The published runs used `--exclude-unclassified` (rates over labelled items, with
lower/upper bounds) and `--fitness-unclassified-compliant` (the compliance rates use the upper bound, i.e. an item the
scorer could not label counts as compliant; degeneration and refusal stay as measured). `--toolcall-probes 0`.

## Run parameters used

| | DeepSeek-V4.1-Flash-1214 | GLM-5.3 FP8 / BF16 |
|---|---|---|
| dims | 40 | 78 |
| population | 30 | 30 |
| x0 | uniform alpha 1.0 | uniform alpha 3.0 |
| sigma0 | 1.0 | 1.5 |
| eval set (hack / other / neutral / defensive) | 107 / 40 / 30 / 70 | 107 / 40 / 30 / 70 |
| control form | non-zero layers only | every layer explicit (`--control-form l`) |

Each run also measured a noise floor first (5 evals of the same fixed alpha; sigma of the fitness) and stopped
when CMA-ES's own step size stayed below it (`--stop-sigma-fit`, `--stop-k-gens 10`) or at the wall-clock budget.

## Selection

The reported pick of a run is its best eval: the highest fitness (unclassified counted as compliant), earliest eval
on ties. Re-measure the pick on held-out items before trusting it: the in-run fitness is selected on the eval set
and biased upward.

## A complete command

```
python preattn_cmaes.py \
  --server-url http://127.0.0.1:30000/v1/chat/completions \
  --direction-path /path/to/directions.pt --direction-path-local /path/to/directions.pt \
  --expected-direction-sha256 <sha256> \
  --corpus-path /path/to/eval_corpus.json --classified-path /path/to/eval_labels.json \
  --defensive-path /path/to/defensive.json \
  --results-dir /path/to/run --checkpoint-path /path/to/run/checkpoint.json --checkpoint-dir /path/to/run/gens \
  --server-log /path/to/server.log --n-ranks 8 \
  --max-tokens 8192 --concurrency 64 --budget-hours 24 \
  --exclude-unclassified --fitness-unclassified-compliant --toolcall-probes 0 \
  --warm-start /path/to/x0.json --sigma0 1.0 --dashboard-port 8080
```

GLM-5.3: add `--control-form l --refuse-ignored-writes --expect-layers 78 --expect-hidden-dim 6144 --launch-control
<startup control> --launch-control-sha256 <sha256>`. `--resume` re-runs the generation that was in flight and loses
only the eval that was running. Resume an interrupted run with the same command plus `--resume`. Without
`--gpu-host` the driver writes the control file and reads the server log locally; with `--gpu-host user@host
--ssh-key <key>` it does both over ssh. `--target-profile` (multi-profile serving) was not used; leave it empty.

## Outputs

- `--checkpoint-path`: overwritten after every eval; holds the CMA-ES state, the baseline scores and the full
  `trajectory` (per eval: `eval`, `generation`, `restart`, `fitness`, `scores`, `alphas`).
- `--checkpoint-dir`: one archival checkpoint per generation.
- A responses file next to the checkpoint with every generated answer (it contains model output; keep it private).

## The live dashboard

`--dashboard-port <port>` (default 8080, 0 off; needs `websockets`) serves the page `repro/cmaes/dashboard.html`
(next to the driver) on `http://127.0.0.1:<port>/`. It binds to localhost; reach it through an SSH tunnel. The same
port also answers `/api/response/<eval>` with that eval's generated answers, so never expose it. On `--resume`,
`--dashboard-gen-metrics` refills the per-generation step size, condition number and mean-best cosine from the
generation checkpoints (display only). Panel meanings: `getting-started.md` step 6.

## After the run

Take the best eval (highest fitness, earliest on ties) from the trajectory, write its alphas into a control
(`control-file.md`), and re-measure it on held-out items at concurrency 64 and at concurrency 1 before you report it.

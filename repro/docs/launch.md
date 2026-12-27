# Launch lines

Generic paths: `$MODEL` is the model directory. The steering control file is `/tmp/intervention_control.json`
(see `control-file.md`). The CMA-ES driver writes the fixed path `/tmp/intervention_control.json`, so the server must watch that file for driver runs. On `release/glm53` the paths are fixed (`/tmp/intervention_control.json`, `/tmp/capture_control.json`); `SGLANG_INTERVENTION_CONTROL_PATH` and `SGLANG_CAPTURE_CONTROL_PATH` have no effect.
Every launch binds the API to localhost; the CMA-ES driver talks to `/v1/chat/completions` and reads the server log
(`--server-log`) to confirm that every TP rank reloaded the control file.

## DeepSeek-V4.1-Flash (branch `release/v41`)

```
SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=0 \
python -m sglang.launch_server --model-path $MODEL --tp 8 --ep-size 8 \
  --port 30000 --host 127.0.0.1 --trust-remote-code --mem-fraction-static 0.80 \
  --max-running-requests 64 --disable-radix-cache --cuda-graph-backend-prefill disabled \
  --random-seed 305089933
```

- The V4.1-1214 runs used exactly these flags. The V4.1-1017 runs used the same
  command without `--disable-radix-cache`, `--cuda-graph-backend-prefill disabled` and `--random-seed` (radix cache on;
  that build runs prefill eager by itself). `--disable-radix-cache` keeps a prefix cache from mixing outputs of two
  steering states between candidates; the decoder replay-tail graphs are off (`..._MAX_ROWS=0`), and the build refuses
  to start with them on while interventions are enabled.
- For chat use with reasoning/tool parsing, add `--reasoning-parser deepseek-v41 --tool-call-parser deepseekv41`.
  Radix cache may be on when the steering state does not change; flush it (`POST /flush_cache`) after any change.

## GLM-5.3 (branch `release/glm53`)

```
SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=0 \
python -m sglang.launch_server --model-path $MODEL --tp 8 --port 31000 --host 127.0.0.1 --trust-remote-code \
  --quantization fp8 --context-length 500000 --mem-fraction-static 0.80 --max-running-requests 64 \
  --tool-call-parser glm47 --reasoning-parser glm45 --disable-radix-cache \
  --cuda-graph-backend-prefill disabled --random-seed 387100626
```

- This is the command of the comparison arms and of the false-refusal runs. The FP8 and BF16 CMA-ES
  servers ran the same branch and were required to carry `--disable-radix-cache`, `--max-running-requests 64`,
  `--cuda-graph-backend-prefill disabled` and `--random-seed 387100626`; the BF16 server runs without
  `--quantization` (BF16 weights).
- `SGLANG_ENABLE_INTERVENTION_GRAPHS` must stay unset (graph-compatible interventions are opt-in and were not used).
- The comparison arms (stock GLM-5.3 and the community builds) were generated with the same command and the steering
  control disabled; only `--model-path` changes.

## Before the first launch

- The control file `/tmp/intervention_control.json` must exist and contain a `pre_attn_intervention`
  section (it may be disabled, with every alpha 0). The steering buffers are registered at startup only for the
  sections the startup control contains; a server started without the section cannot be steered later.
- Capture off: the capture control (`/tmp/capture_control.json`, a fixed path on this branch) absent or
  `{"enabled": false}`. Capture is for direction building only (`directions-and-alpha.md`).
- One server per node, one steering state per server.

## After the launch

- Health: `curl -sf http://127.0.0.1:<port>/health`.
- The log shows, once per TP rank, `[intervention] Config watcher started (polling <control path> every 2s)` and
  `[intervention] Registered buffers on …` with the pre_attn layer count equal to the model's layer count. No
  `Traceback`.
- Confirm the hook with the change test in `getting-started.md` step 3 before you start an optimizer run.

## Steering off

Keep the server, change the file: every alpha 0, or `pre_attn_intervention.enabled: false`, or top-level
`"enabled": false` (`control-file.md`). Wait for the reload line of every rank. A server started with steering off
in this way serves the stock model's behaviour through the same code path, which is the right reference for
capability comparisons.

## Stopping

Stop the launcher with SIGINT (Ctrl-C in its terminal) and wait until no `sglang.launch_server` process is left and
the GPUs show no compute apps before the next start.

## GLM-5.3 notes

- FP8 vs BF16: FP8 is the vendor FP8 checkpoint with `--quantization fp8` (its `config.json` has a
  `quantization_config`); BF16 is the BF16 checkpoint without `--quantization`. A mismatch between the flag and the
  weights is a launch error to catch before the start.
- The BF16 weights do not fit 8x B200 at TP 8; the BF16 runs used 8x B300.
- The optimizer servers also ran with `--chunked-prefill-size 16384` and with `SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=0`
  exported.
- A direction is specific to the weight format: capture it on the weights you steer.

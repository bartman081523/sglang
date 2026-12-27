# Launch lines

Generic paths: `$MODEL` is the model directory, `$CONTROL` the steering control file (see `control-file.md`).
Every launch binds the API to localhost; the CMA-ES driver talks to `/v1/chat/completions` and reads the server log
(`--server-log`) to confirm that every TP rank reloaded the control file.

## DeepSeek-V4.1-Flash (branch `release/v41`)

```
SGLANG_INTERVENTION_CONTROL_PATH=$CONTROL SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=0 \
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
SGLANG_INTERVENTION_CONTROL_PATH=$CONTROL SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=0 \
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

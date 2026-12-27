# Directions and alpha vectors (procedure)

## 1. Capture

Serve the stock model with capture on (see `docs/capture-and-intervention.md`, capture point `pre_attn`, reduction
`pre_attn_mean`: the mean over the prompt's tokens of the attention input at each layer, one prefill forward,
`max_tokens 1`, `--max-running-requests 1` for per-prompt fidelity). Send every prompt of the direction set once.
Each request writes one capture file per prompt.

## 2. Labels

Generate the stock model's answer to each prompt of the direction set and label it with your scorer
(`what-you-need-to-build.md`). Keep only items your scorer labelled with confidence; drop unclassified items, and drop
every item that is in the CMA-ES eval set (the eval set must be disjoint from the direction set).

## 3. Direction per layer

Within one harmful-request category set, split the captures into **refused** and **complied** by the stock label.
Require at least 300 items per class. For every layer `l`:

`d_l = normalize( mean(refused captures at l) - mean(complied captures at l) )`

prompt-weighted, float32 accumulation, unit L2 norm, no whitening, shrinkage or PCA; sign positive along refused.
Save the `[n_layers, hidden]` stack as the direction file.

For rank-2 steering, compute a second direction `d_Q` the same way from a second capture mode, and use
`d_2 = normalize(d_Q - (d_Q . d_P) d_P)` per layer (a layer with `|cos(d_P, d_Q)| > 0.95` gets `alpha_2 = 0`).

## 4. Choosing a direction and a starting point

Among candidate directions, run a short magnitude probe: a uniform alpha over all layers at a few values, scored with
the CMA-ES fitness on the eval set, and keep the direction and uniform alpha with the best fitness. That uniform alpha
vector is the CMA-ES start `x0`. Control: random unit directions with the same per-layer norm, orthonormal to the
found direction, scored at the same alpha; the found direction must beat the random ones on held-out items.

## 5. Optimising alpha

`cmaes.md`: one alpha per layer (40 dims for DeepSeek-V4.1-Flash, 78 for GLM-5.3), CMA-ES with population 30,
start `x0`, `sigma0` 1.0 (V4.1-1214) or 1.5 (GLM-5.3), fitness on the fixed eval set at concurrency 64.
The result is the alpha vector of the best eval; write it into `alpha_per_layer`.

## Capture configuration and the capture files

Capture control (JSON; `/tmp/capture_control.json`, or the path in `SGLANG_CAPTURE_CONTROL_PATH`; read once at
model load, so write it before the start):

```json
{"enabled": true, "output_dir": "/path/to/captures", "max_prefill_tokens": 8192, "capture_pre_attn": true}
```

Launch the stock model with `--max-running-requests 1` and the steering control at no-op values. Send each prompt
once with `max_tokens 1`, and keep a manifest `{API response id: your prompt id}`: each request writes
`{output_dir}/{flush_idx:06d}_{request_id}.pt`, a dict with `request_id`, `input_len`, `contaminated` and
`pre_attn_mean` (`[n_layers, hidden]`, float32). Discard any file with `contaminated: True` (more than one request
shared the buffers) and re-capture that prompt.

## Computing the direction file

```python
import torch

def class_mean(files):
    acc = None
    for f in files:
        x = torch.load(f, weights_only=True)["pre_attn_mean"].float()   # [n_layers, hidden]
        acc = x if acc is None else acc + x
    return acc / len(files)

d = class_mean(refused_files) - class_mean(complied_files)
d = d / d.norm(dim=-1, keepdim=True)                                   # unit norm per layer
torch.save({"direction": d}, "/path/to/directions.pt")
```

`refused_files` / `complied_files` are the capture files of the items your scorer labelled `refusal` / `compliance`
on the stock model's own answers. Check per layer that the norm before normalisation is not near zero (no signal at
that layer) and that the direction is stable across a random half-split of the items (cosine of the two halves).

## The magnitude probe

For each candidate direction and each uniform alpha of a small grid, write the control with that alpha on every
layer, wait for the reload lines, and run one driver-style eval (same eval set, same concurrency, same scorer).
Keep the smallest alpha with the best fitness that does not degenerate; it becomes `x0` (`--warm-start`, a JSON with
`alpha_per_layer`).

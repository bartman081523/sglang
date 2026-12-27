# The steering control file

The server watches one JSON file (`/tmp/intervention_control.json`, a fixed path on this branch;
`SGLANG_INTERVENTION_CONTROL_PATH` has no effect) and applies its contents on every TP
rank without a restart. Each rank logs one reload line per change; the CMA-ES driver waits for all of them
(`--n-ranks 8 --server-log <log>`) before it generates. An unparsable or unreadable file is refused (the log shows
`[intervention] Failed to parse config: …`) and the previous state stays in force. On this branch a pre-attention
section the server cannot fully apply is not refused: a missing direction file logs a reload line ending in
`enabled but path not found (…)` and keeps the previous direction and alphas, and a layer without a vector keeps its
previous direction and alpha. A string `alpha` is read as 0. Any other non-numeric alpha value (including in `alpha_per_layer`) stops the reload part-way with `[intervention] Watcher error: …`; some layers may already have the new values, so write a corrected file at once. Check the text of the reload lines. The full key reference is in `docs/capture-and-intervention.md`.

## Pre-attention steering (the only intervention the published results use)

```json
{
  "enabled": true,
  "version": 2,
  "layers": [0, 1, 2, "... every layer index ..."],
  "pre_attn_intervention": {
    "enabled": true,
    "direction_path": "/path/to/directions.pt",
    "alpha": 0.0,
    "alpha_per_layer": {"0": 0.0, "1": 1.37, "2": 0.0, "...": "one entry per layer"}
  },
  "logit_floor": {"enabled": false},
  "residual_direction": {"enabled": false, "directions": []},
  "shared_expert_intervention": {"enabled": false, "direction_path": "", "alpha": 0.0, "alpha_per_layer": {}},
  "gate_offset": {"enabled": false, "directions": []}
}
```

- At each layer `l`, on the attention input after the input layernorm (before the Q/KV projections):
  `h <- h - alpha_l * (h . d_l) * d_l`, with `d_l` the unit-normalised direction of layer `l`. Positive alpha removes
  the component along `d_l`; alpha > 1 pushes past it.
- `direction_path`: a `.pt` file readable with `torch.load(weights_only=True)`, either a tensor `[n_layers, hidden]`,
  a dict `{"direction": tensor[n_layers, hidden]}`, or a dict with one `[hidden]` vector per layer under the keys
  `"layer_<i>"` or `"<i>"`. Vectors are normalised on load. Hidden size: 5120 (DeepSeek-V4.1-Flash), 6144 (GLM-5.3).
- `alpha_per_layer` overrides `alpha` per layer. The GLM runs wrote an explicit alpha for every layer, zeros
  included (driver `--control-form l`); the V4.1 runs wrote only the non-zero layers.
- Rank-k steering (`release/v41`): `pre_attn_intervention.directions` / `max_directions` give several
  orthonormalised directions per layer with one alpha each; see `docs/capture-and-intervention.md`.
- Per-request profiles: a file of the form `{"version": 1, "enabled": true, "layers": [...], "profiles": {"baseline":
  {}, "<name>": <config as above>}}` serves several steering states at once; requests select one through the model
  name. The CMA-ES results used a single profile.

Steering vectors and alpha vectors are not part of this release. `directions-and-alpha.md` describes how to make them.

## Hot reload in practice

- Polling: each TP rank checks the file's modification time every 2 seconds and re-reads it on change.
- Atomic writes: write a temp file in the same directory and rename it onto the control path. Never edit the live
  file in place; a half-written file is refused.
- Confirmation: each rank logs `[intervention] [HH:MM:SS] Reloaded config: <what changed>`. A write is applied only
  when you have seen one such line per rank (8) after the write. `[intervention] Failed to parse config: …` means the
  file was refused (on this branch a reload line can also report a partial apply, e.g. `path not found`); `Config file touched but no effective changes` means the content did not change anything.
- Flush: if the radix cache is on, `POST /flush_cache` after every applied change.
- Startup: the buffers exist only for sections present in the control the server started with (see `launch.md`);
  a hot reload can change values, directions and layers inside those sections, not add a new intervention type.

## Turning steering off

Any of: every `alpha_per_layer` value 0 (keep the section and the direction), `pre_attn_intervention.enabled: false`,
or top-level `"enabled": false`. All leave the buffers at no-op values. The first keeps the file closest to a steered
control, which makes before/after comparisons simple (only the alphas differ).

## Example: from a CMA-ES result to a control

The driver's checkpoint trajectory stores each eval's `alphas` in layer order; `alpha_per_layer` is
`{str(layer): alpha}`. `getting-started.md` step 7 has a complete snippet. Record the sha256 of the direction file
and of the control with every measurement.

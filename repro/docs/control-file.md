# The steering control file

The server watches one JSON file (path from `SGLANG_INTERVENTION_CONTROL_PATH`) and applies its contents on every TP
rank without a restart. Each rank logs one reload line per change; the CMA-ES driver waits for all of them
(`--n-ranks 8 --server-log <log>`) before it generates. A file the server cannot apply (missing direction file, a
target layer without a vector, an invalid value) fails closed: the affected alphas go to 0 and the log carries a
refusal line. The full key reference is in `docs/capture-and-intervention.md`.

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

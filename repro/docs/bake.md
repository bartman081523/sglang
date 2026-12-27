# Baking the steering into the weights (GLM-5.3)

The runtime hook changes the input-layernorm output of layer `l` as `h <- h (I - a_l d_l d_l^T)`. Every weight that
reads `h` can absorb that change: `W' = W (I - a_l d_l d_l^T)`. On GLM-5.3 the readers are `self_attn.q_a_proj`,
`self_attn.kv_a_proj_with_mqa`, `indexer.wk` (FP8) and `indexer.weights_proj` (BF16, edited exactly). Tools in
`repro/bake/` (CPU only; `torch`, `safetensors`):

- **FP8 route** (`bake_preattn_glm53_spr.py` + `spr_core.py`): starts from the vendor FP8 checkpoint and keeps every
  block scale. For each FP8 tensor it builds three candidates, chooses one by a fixed rule, and writes only the
  modified shards (everything else is linked to the source):
  - SPR (subspace-preserving requantization): move a minimal set of codes by one e4m3 step per row so that the
    change along `d` matches the target `-a (W_i . d)`;
  - RTN: round-to-nearest of `W'` on the vendor scales;
  - B4: RTN plus one-step corrections of the remaining along-`d` residual.
  A candidate qualifies if (it preserves at least 99 % of the intended along-`d` change and its relative along-`d`
  residual is at most 0.02) or its absolute along-`d` residual is at most 0.005; among qualifying candidates the one with the least off-`d` change wins
  (ties: SPR, B4, RTN). `bake_report.json` records every candidate's statistics.
- **BF16 route** (`bake_preattn_glm53_bf16arm.py` + `bf16arm_core.py`): edits the BF16 checkpoint exactly in fp32
  and requantizes every tensor that is FP8 in the vendor checkpoint (128 x 128 blocks, `scale_inv = amax / 448`,
  RTN). `--mode unedited` builds the unedited requantization as a control.

Both tools take the control file and the direction file (with their sha256) and refuse a control whose runtime
effect is not pre-attention steering alone. Tests: `test_spr_core.py`, `test_bake_preattn_glm53_spr.py`,
`test_bake_preattn_glm53_bf16arm.py` (synthetic tensors only).

Limitation: serving a baked checkpoint on unmodified upstream SGLang was not tested.

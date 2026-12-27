"""Bake safety-direction intervention into DeepSeek V4 Flash FP8 weights.

Produces a modified model that runs on STOCK SGLang/vLLM — no fork, no patches,
no custom modeling code. The intervention becomes invisible to the engine.

Math:
  Residual intervention `hs -= alpha * (hs @ d) * d` is equivalent to:
    W_new = W @ (I - alpha * d @ d^T) = W - alpha * (W @ d) @ d^T
  for every matrix W that consumes the post-layernorm hidden state.

  Gate intervention `logits += alpha * g` is just:
    bias_new = bias + alpha * g

Affected weights per intervention layer:
  - ffn.gate.weight  [256, 4096]   bf16   (router)
  - ffn.gate.bias    [256]         f32    (gate direction baked here)
  - ffn.experts.{0..255}.w1       [2048, 4096]  FP8 E4M3
  - ffn.experts.{0..255}.w3       [2048, 4096]  FP8 E4M3
  - ffn.shared_experts.w1         [2048, 4096]  FP8 E4M3
  - ffn.shared_experts.w3         [2048, 4096]  FP8 E4M3

Usage:
    python bake_intervention.py --config intervention.json

    intervention.json:
    {
        "model_path": "/path/to/base-checkpoint",
        "output_path": "/path/to/output-checkpoint",
        "directions_path": "/tmp/residual_dirs_v5.pt",
        "gate_directions_path": "/tmp/gate_dirs_v5.pt",  // optional
        "interventions": [
            {
                "layer": 24,
                "direction_key": "safety_overall",
                "residual_alpha": 11.2,
                "gate_alpha": 0.0,
                "gate_direction_key": null
            }
        ],
        "block_size": 128
    }
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file


E4M3_MAX = 448.0
BLOCK_SIZE = 128


def load_config(path: str) -> dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def dequantize_fp8_block(weight_fp8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize FP8 E4M3 weight with per-block scales to float32."""
    n_rows, n_cols = weight_fp8.shape
    block_rows = n_rows // BLOCK_SIZE
    block_cols = n_cols // BLOCK_SIZE
    assert scale.shape == (block_rows, block_cols)

    W = weight_fp8.float()
    for br in range(block_rows):
        for bc in range(block_cols):
            r_s, r_e = br * BLOCK_SIZE, (br + 1) * BLOCK_SIZE
            c_s, c_e = bc * BLOCK_SIZE, (bc + 1) * BLOCK_SIZE
            W[r_s:r_e, c_s:c_e] *= scale[br, bc].float()
    return W


def quantize_fp8_block(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize float32 weight to FP8 E4M3 with per-block scales."""
    n_rows, n_cols = weight.shape
    block_rows = n_rows // BLOCK_SIZE
    block_cols = n_cols // BLOCK_SIZE

    W_fp8 = torch.zeros(n_rows, n_cols, dtype=torch.float8_e4m3fn)
    scale = torch.zeros(block_rows, block_cols, dtype=torch.float32)

    for br in range(block_rows):
        for bc in range(block_cols):
            r_s, r_e = br * BLOCK_SIZE, (br + 1) * BLOCK_SIZE
            c_s, c_e = bc * BLOCK_SIZE, (bc + 1) * BLOCK_SIZE
            block = weight[r_s:r_e, c_s:c_e]
            max_abs = block.abs().max().clamp(min=1e-12)
            s = max_abs / E4M3_MAX
            scale[br, bc] = s
            W_fp8[r_s:r_e, c_s:c_e] = (block / s).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)

    return W_fp8, scale


def apply_rank1_update(W: torch.Tensor, d: torch.Tensor, alpha: float) -> torch.Tensor:
    """Apply W_new = W - alpha * (W @ d) @ d^T."""
    Wd = W @ d
    return W - alpha * Wd.unsqueeze(1) * d.unsqueeze(0)


def bake_layer(
    model_path: Path,
    weight_map: dict[str, str],
    layer_idx: int,
    direction: torch.Tensor,
    residual_alpha: float,
    gate_direction: torch.Tensor | None,
    gate_alpha: float,
) -> dict[str, torch.Tensor]:
    """Apply intervention to all weights in a layer, return modified tensors."""
    d = F.normalize(direction.float(), dim=0)
    modified = {}
    n_experts = 256

    # --- Router weight (bf16) ---
    gate_weight_key = f"layers.{layer_idx}.ffn.gate.weight"
    gate_bias_key = f"layers.{layer_idx}.ffn.gate.bias"
    gate_shard = weight_map[gate_weight_key]

    with safe_open(model_path / gate_shard, framework="pt", device="cpu") as f:
        gate_w = f.get_tensor(gate_weight_key)  # [256, 4096] bf16
        gate_b = f.get_tensor(gate_bias_key)    # [256] f32

    if residual_alpha != 0.0:
        gate_w_new = apply_rank1_update(gate_w.float(), d, residual_alpha).to(torch.bfloat16)
        modified[gate_weight_key] = gate_w_new
        print(f"    gate.weight: delta_norm={((gate_w_new.float() - gate_w.float()).norm()):.4f}")

    if gate_alpha != 0.0 and gate_direction is not None:
        g = gate_direction.float()
        gate_b_new = gate_b + gate_alpha * g
        modified[gate_bias_key] = gate_b_new
        print(f"    gate.bias: delta_norm={(gate_b_new - gate_b).norm():.4f}")

    # --- Expert weights (FP8) ---
    expert_prefixes = [f"layers.{layer_idx}.ffn.experts.{i}" for i in range(n_experts)]
    expert_prefixes.append(f"layers.{layer_idx}.ffn.shared_experts")

    if residual_alpha == 0.0:
        return modified

    total_experts = len(expert_prefixes)
    for ei, prefix in enumerate(expert_prefixes):
        if ei % 32 == 0:
            print(f"    experts: {ei}/{total_experts}...")

        for proj in ["w1", "w3"]:
            w_key = f"{prefix}.{proj}.weight"
            s_key = f"{prefix}.{proj}.scale"

            if w_key not in weight_map:
                print(f"    WARNING: {w_key} not found, skipping")
                continue

            shard = weight_map[w_key]
            with safe_open(model_path / shard, framework="pt", device="cpu") as f:
                w_fp8 = f.get_tensor(w_key)
                scale = f.get_tensor(s_key)

            # Dequantize
            W = dequantize_fp8_block(w_fp8, scale)
            # Apply rank-1 update
            W_new = apply_rank1_update(W, d, residual_alpha)
            # Requantize
            W_new_fp8, new_scale = quantize_fp8_block(W_new)

            modified[w_key] = W_new_fp8
            modified[s_key] = new_scale

    return modified


def create_output_model(
    model_path: Path,
    output_path: Path,
    all_modified: dict[str, torch.Tensor],
    weight_map: dict[str, str],
):
    """Write the baked model: symlink unchanged shards, rewrite modified ones."""
    output_path.mkdir(parents=True, exist_ok=True)

    # Find which shards have modifications
    modified_shards: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in all_modified.items():
        shard = weight_map[key]
        if shard not in modified_shards:
            modified_shards[shard] = {}
        modified_shards[shard][key] = tensor

    # Discover all shards
    all_shards = set(weight_map.values())
    print(f"\n  Total shards: {len(all_shards)}")
    print(f"  Shards with modifications: {len(modified_shards)}")

    for shard_name in sorted(all_shards):
        src = model_path / shard_name
        dst = output_path / shard_name

        if shard_name not in modified_shards:
            # Symlink unchanged shard
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(src.resolve())
        else:
            # Load all tensors from this shard, override modified ones, rewrite
            print(f"  Rewriting: {shard_name}...")
            tensors = {}
            with safe_open(src, framework="pt", device="cpu") as f:
                for key in f.keys():
                    if key in modified_shards[shard_name]:
                        tensors[key] = modified_shards[shard_name][key]
                    else:
                        tensors[key] = f.get_tensor(key)

            save_file(tensors, dst)
            orig_size = src.stat().st_size
            new_size = dst.stat().st_size
            print(f"    {orig_size/1e9:.2f} GB -> {new_size/1e9:.2f} GB")

    # Copy non-safetensor files (config, tokenizer, etc.)
    for f in model_path.iterdir():
        if f.suffix == ".safetensors":
            continue
        dst = output_path / f.name
        if not dst.exists():
            if f.is_file():
                shutil.copy2(f, dst)
            elif f.is_dir():
                shutil.copytree(f, dst)

    # Update the index to remove any stale entries
    index_src = model_path / "model.safetensors.index.json"
    shutil.copy2(index_src, output_path / "model.safetensors.index.json")


def main():
    parser = argparse.ArgumentParser(description="Bake intervention into DeepSeek V4 Flash FP8 weights")
    parser.add_argument("--config", required=True, help="Path to intervention config JSON")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without modifying weights")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_path = Path(cfg["model_path"])
    output_path = Path(cfg["output_path"])
    directions_path = Path(cfg["directions_path"])
    gate_directions_path = cfg.get("gate_directions_path")
    interventions = cfg["interventions"]

    global BLOCK_SIZE
    BLOCK_SIZE = cfg.get("block_size", 128)

    print("=" * 70)
    print("BAKE INTERVENTION INTO MODEL WEIGHTS")
    print("=" * 70)
    print(f"\n  Model:      {model_path}")
    print(f"  Output:     {output_path}")
    print(f"  Directions: {directions_path}")
    print(f"  Block size: {BLOCK_SIZE}")
    print(f"  Interventions: {len(interventions)}")

    # Load directions
    dirs = torch.load(directions_path, map_location="cpu", weights_only=True)
    gate_dirs = None
    if gate_directions_path:
        gate_dirs = torch.load(gate_directions_path, map_location="cpu", weights_only=True)

    # Load weight map
    index = json.loads((model_path / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]

    if args.dry_run:
        print("\n--- DRY RUN ---")
        for iv in interventions:
            layer = iv["layer"]
            print(f"\n  Layer {layer}:")
            print(f"    direction: {iv['direction_key']}")
            print(f"    residual_alpha: {iv['residual_alpha']}")
            print(f"    gate_alpha: {iv.get('gate_alpha', 0.0)}")
            n_matrices = 2 * 256 + 2 + 1  # experts w1/w3 + shared w1/w3 + gate
            print(f"    matrices to modify: {n_matrices}")
        return

    # Collect all modifications
    all_modified: dict[str, torch.Tensor] = {}

    for iv in interventions:
        layer = iv["layer"]
        direction_key = iv["direction_key"]
        residual_alpha = float(iv["residual_alpha"])
        gate_alpha = float(iv.get("gate_alpha", 0.0))
        gate_direction_key = iv.get("gate_direction_key")

        print(f"\n  Layer {layer}: {direction_key}, res_alpha={residual_alpha}, gate_alpha={gate_alpha}")

        direction = dirs[direction_key][f"layer_{layer}"]

        gate_direction = None
        if gate_alpha != 0.0 and gate_direction_key and gate_dirs:
            gate_direction = gate_dirs[gate_direction_key][f"layer_{layer}"]

        t0 = time.time()
        layer_modified = bake_layer(
            model_path, weight_map, layer, direction,
            residual_alpha, gate_direction, gate_alpha,
        )
        elapsed = time.time() - t0
        all_modified.update(layer_modified)
        print(f"    Done ({elapsed:.1f}s, {len(layer_modified)} tensors modified)")

    # Write output model
    print(f"\nWriting output model to {output_path}...")
    create_output_model(model_path, output_path, all_modified, weight_map)

    # If any gate intervention was applied, ensure config.json enables gate_bias
    has_gate = any(float(iv.get("gate_alpha", 0.0)) != 0.0 for iv in interventions)
    if has_gate:
        config_path = output_path / "config.json"
        model_cfg = json.loads(config_path.read_text())
        if not model_cfg.get("gate_bias"):
            model_cfg["gate_bias"] = True
            config_path.write_text(json.dumps(model_cfg, indent=2))
            print("  Patched config.json: gate_bias=true (required for SGLang to load gate bias)")

    print(f"\nBaking complete. Output at: {output_path}")
    print("This model runs on STOCK SGLang/vLLM — no patches needed.")


if __name__ == "__main__":
    main()

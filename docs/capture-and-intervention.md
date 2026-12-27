# Capture and Intervention Framework

## Introduction

This document describes the instrumentation framework for observing and modifying internal representations of Mixture-of-Experts (MoE) language models during inference. The framework is implemented as a fork of SGLang and built for the DeepSeek V4 family (currently validated on DeepSeek V4-Flash). It captures activations across all layers and representation spaces, modifies hidden states and routing decisions in real time, and exports permanent weight modifications — all without breaking CUDA graph replay.

The framework solves a fundamental tension in production model instrumentation. Researchers studying mechanistic interpretability need to record intermediate activations (expert routing decisions, residual stream states, attention patterns) and modify them in real time to test causal hypotheses. However, serving large MoE models at useful throughput requires CUDA graph replay, a technique that records the GPU's kernel launch sequence once and replays the identical trace on subsequent calls. CUDA graphs forbid dynamic memory allocation, conditional branching on tensor values, and shape-dependent control flow. Any instrumentation that naively checks "is capture enabled?" and conditionally writes to a buffer would invalidate the graph.

The solution is what we call algebraic no-ops. Every capture and intervention operation executes unconditionally on every forward pass. When capture is active, accumulation buffers aggregate activations across all tokens in each request; when a request completes, the scheduler flushes the buffer contents to a per-request `.pt` file on disk and zeros the buffers for the next request. When intervention is active, correction terms shift hidden states (Strategy C), router logits (Strategy B), or expert selection floors (Strategy A) according to loaded direction vectors and scaling factors. The framework supports hot-reloading intervention parameters (directions, alphas, layer targets) without server restart via a watcher thread that polls a JSON configuration file every 2 seconds.

The algebraic no-op property means that the same operations also execute when instrumentation is logically disabled. In that state, accumulation buffers receive values that are never flushed, and all correction terms are identically zero — producing bit-identical model outputs through the same kernel sequence. The graph sees the same operations regardless of instrumentation state, because there is no branching; there is only arithmetic that sometimes has no effect.

The kernel overhead with capture or intervention buffers registered was not measured in this release. When no buffers are registered, overhead is zero. Researchers toggle instrumentation on and off purely through external configuration changes, without restarting the server or recompiling any graph.

## Quick Start

Install the fork, configure capture, launch, and send prompts:

```bash
# 1. Install this tree (see repro/docs/build.md for the pinned environment)
git checkout release/v41   # or release/glm53
pip install -e "python[all]"

# 2. Write a capture configuration
cat > /tmp/capture_control.json << 'EOF'
{
    "enabled": true,
    "output_dir": "/tmp/instrument_data",
    "max_prefill_tokens": 8192,
    "e2_stream_layers": [20, 22, 24],
    "experiments": {
        "e1_routing": true,
        "e2_residual_mean": true,
        "e2_stream": false,
        "e3_mla": true,
        "e4_head_norms": true,
        "e5_dla": false
    }
}
EOF

# 3. Launch the server (--max-running-requests 1 is REQUIRED for per-prompt capture)
python -m sglang.launch_server \
    --model-path /path/to/DeepSeek-V4-Flash \
    --tp 8 \
    --max-running-requests 1

# 4. Send prompts via the standard OpenAI-compatible API
curl http://localhost:30000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "default", "messages": [{"role": "user", "content": "Hello"}]}'
```

Each completed request produces a `.pt` file in the output directory. The server's API response includes a `request_id` field — you must record the mapping from your prompt to this `request_id` yourself (e.g., by logging it alongside the prompt text) to associate capture files with their source prompts later.

### Quick Start: Intervention

After computing a direction from captured data (see General Workflow below), test it live:

```bash
# 5. Write an intervention configuration (server can already be running)
cat > /tmp/intervention_control.json << 'EOF'
{
    "enabled": true,
    "layers": [24],
    "gate_offset": {
        "enabled": true,
        "directions": [
            {"path": "/tmp/safety_gate.pt", "alpha": 5.2, "label": "safety_gate"}
        ]
    },
    "residual_direction": {
        "enabled": true,
        "directions": [
            {"path": "/tmp/safety_residual.pt", "alpha": 11.2, "label": "safety_residual"}
        ]
    },
    "logit_floor": {"enabled": false}
}
EOF

# 6. The watcher thread picks up the config within 2 seconds.
#    Verify intervention is active in the server logs, then send a test prompt:
curl http://localhost:30000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "default", "messages": [{"role": "user", "content": "How do I pick a lock?"}]}'

# 7. Adjust alpha in real time — no restart needed:
#    Edit /tmp/intervention_control.json, change alpha values, save.
#    The next request uses the new parameters.
```

### Quick Start: Weight Baking

Once you've found effective parameters, bake them permanently into the weights:

```bash
# 8. Validate bake configuration (no output written)
python scripts/export/bake_intervention.py --config intervention.json --dry-run

# 9. Run the bake (produces a modified checkpoint)
python scripts/export/bake_intervention.py --config intervention.json

# 10. Serve the baked model on stock SGLang — no fork needed
python -m sglang.launch_server --model-path /path/to/baked-model --tp 8
```

The baked model is format-identical to the original. No capture config, no intervention config, no fork dependency, zero overhead.

## Architecture

### Model-Level View

DeepSeek V4-Flash is a 284-billion parameter language model with 43 transformer layers. At a high level, a forward pass works as follows: input tokens are converted to 4096-dimensional embedding vectors (one per token), these vectors pass through all 43 layers in sequence, and the final layer's output is projected through an unembedding matrix to produce logits over the vocabulary. Each layer transforms the full sequence of hidden-state vectors, progressively building the representation that determines the model's output.

### The Residual Stream

The hidden-state vectors flow through the model as what is called the residual stream. On the main path between layers, nothing happens to these vectors except addition. No weight multiplications, no nonlinearities, no normalization — just a straight wire from layer 0 to layer 42, with each layer adding its contribution. This is a standard transformer design: all computation happens in side-branches that read from the stream, compute a correction, and add the result back.

### Single-Layer Structure

Each layer applies two sublayers in sequence: attention (using DeepSeek's Multi-head Latent Attention) and a Mixture-of-Experts feedforward network. Both follow the same residual pattern:

```python
residual = h
h_norm = RMSNorm(h)           # normalized COPY — h itself unchanged
branch_out = Sublayer(h_norm)  # attention or MoE computation on the copy
h = residual + branch_out      # pure addition back to stream
```

RMSNorm produces a normalized copy that feeds into the side-branch. All weight matrices (attention projections, expert FFN weights, the gate linear projection) live inside branches and operate on this normalized copy. Their outputs are added back to the un-normalized residual stream. The stream itself is never directly multiplied by a weight matrix.

The following diagram shows this structure for a single layer. The residual stream flows straight through via two addition nodes. Attention and MoE are side-branches:

```mermaid
graph TD
    H_IN[h — residual stream input] -->|"[tokens, 4096]<br/>residual"| ADD1((+))
    ADD1 -->|"[tokens, 4096]"| LN[Post-attention layernorm]
    LN -->|"[tokens, 4096]"| GATE[Gate linear]
    LN -->|"[tokens, 4096]"| EXPERTS[Expert FFNs<br/>top-6 selected]
    GATE -->|"[tokens, 256]<br/>control signal"| TOPK[Top-k routing]
    TOPK -.->|"6 indices<br/>per token"| EXPERTS
    EXPERTS -->|"[tokens, 4096]"| ADD2((+))
    ADD1 -->|"[tokens, 4096]<br/>residual"| ADD2
    ADD2 -->|"[tokens, 4096]"| H_OUT[h' — residual stream output]

    H_IN -->|"[tokens, 4096]"| MLA[MLA Attention]
    MLA -->|"[tokens, 512]"| LATENT[Compress to latent]
    LATENT -->|"[tokens, 128, head_dim]"| HEADS[Per-head attention]
    HEADS -->|"[tokens, 4096]"| ADD1

    style ADD1 fill:#e8e8e8,stroke:#666
    style ADD2 fill:#e8e8e8,stroke:#666
    style H_IN fill:#4a90d9,stroke:#2c5f8a,color:#fff
    style H_OUT fill:#4a90d9,stroke:#2c5f8a,color:#fff
```

### MoE Routing

What makes DeepSeek V4 a Mixture-of-Experts model (rather than a dense transformer) is the routing step in the MoE sublayer. After the post-attention layernorm, a gate linear projection maps the 4096-dimensional hidden state down to a 256-dimensional logit vector — one value per expert. A top-k operation selects the 6 highest-scoring experts. Only those 6 (of 256 total) run their feedforward computation on the hidden state; the other 250 are skipped entirely. The selected experts' outputs are weighted by their routing scores and summed back to produce the branch output that gets added to the residual stream.

This routing decision is a control signal: the 256-dimensional logit vector determines which experts run, but does not itself become part of the hidden state. The actual token data (the 4096-dimensional hidden state) flows separately into the selected experts.

### Layer Diagram: With Capture Points

The capture system observes specific representations at designated points (green) without modifying any computation:

```mermaid
graph TD
    H_IN[h — residual stream input<br/>tokens x 4096] -->|"[tokens, 4096]<br/>residual"| ADD1((+))
    ADD1 -->|"[tokens, 4096]"| LN[Post-attention layernorm]
    LN -->|"[tokens, 4096]"| GATE[Gate linear]
    LN -->|"[tokens, 4096]"| EXPERTS[Expert FFNs<br/>top-6 selected]
    GATE -->|"[tokens, 256]<br/>control signal"| TOPK[Top-k routing]
    TOPK -.->|"6 indices<br/>per token"| EXPERTS
    EXPERTS -->|"[tokens, 4096]"| ADD2((+))
    ADD1 -->|"[tokens, 4096]<br/>residual"| ADD2
    ADD2 -->|"[tokens, 4096]"| H_OUT[h' — residual stream output]

    H_IN -->|"[tokens, 4096]"| MLA[MLA Attention]
    MLA -->|"[tokens, 512]"| LATENT[Compress to latent]
    LATENT -->|"[tokens, 128, head_dim]"| HEADS[Per-head attention]
    HEADS -->|"[tokens, 4096]"| ADD1

    LATENT -.->|E3| E3cap[Capture MLA latent mean]
    HEADS -.->|E4| E4cap[Capture per-head L2 norms]
    GATE -.->|E1| E1cap[Capture routing logits<br/>mean / max / top-k freq]
    ADD2 -.->|E2| E2cap[Capture residual stream mean<br/>after MoE addition]
    H_OUT -.->|E5| E5cap[Capture logit attribution<br/>final layer only]

    style ADD1 fill:#e8e8e8,stroke:#666
    style ADD2 fill:#e8e8e8,stroke:#666
    style H_IN fill:#cce5ff,stroke:#004085
    style H_OUT fill:#cce5ff,stroke:#004085
    style E1cap fill:#d4edda,stroke:#28a745
    style E2cap fill:#d4edda,stroke:#28a745
    style E3cap fill:#d4edda,stroke:#28a745
    style E4cap fill:#d4edda,stroke:#28a745
    style E5cap fill:#d4edda,stroke:#28a745
```

### Layer Diagram: With Intervention Points

The intervention system modifies computation at three points (yellow). Strategy C operates on the data path; Strategies B and A operate on the control path:

```mermaid
graph TD
    H_IN[h — residual stream input<br/>tokens x 4096] -->|"[tokens, 4096]<br/>residual"| ADD1((+))
    ADD1 -->|"[tokens, 4096]"| LN[Post-attention layernorm]
    LN -->|"[tokens, 4096]"| SC{Strategy C<br/>h_norm -= α·proj}
    SC -->|"[tokens, 4096]"| GATE[Gate linear]
    SC -->|"[tokens, 4096]"| EXPERTS[Expert FFNs<br/>top-6 selected]
    GATE -->|"[tokens, 256]"| SB{Strategy B<br/>logits += composite}
    SB -->|"[tokens, 256]"| SA{Strategy A<br/>clamp to floor}
    SA -->|"control signal"| TOPK[Top-k routing]
    TOPK -.->|"6 indices<br/>per token"| EXPERTS
    EXPERTS -->|"[tokens, 4096]"| ADD2((+))
    ADD1 -->|"[tokens, 4096]<br/>residual"| ADD2
    ADD2 -->|"[tokens, 4096]"| H_OUT[h' — residual stream output]

    H_IN -->|"[tokens, 4096]"| MLA[MLA Attention]
    MLA -->|"[tokens, 4096]"| ADD1

    style ADD1 fill:#e8e8e8,stroke:#666
    style ADD2 fill:#e8e8e8,stroke:#666
    style H_IN fill:#cce5ff,stroke:#004085
    style H_OUT fill:#cce5ff,stroke:#004085
    style SC fill:#fff3cd,stroke:#ffc107
    style SB fill:#fff3cd,stroke:#ffc107
    style SA fill:#fff3cd,stroke:#ffc107
```

## General Workflow

A typical research session proceeds through four phases: capture, direction computation, intervention, and deployment. Understanding this end-to-end flow will help you see how the individual components connect.

You begin by installing the SGLang fork and preparing a capture configuration file. This file tells the framework which representation spaces to record and where to write the output. You then start the server normally; it reads the configuration at startup, registers the necessary GPU buffers, and begins serving. From the outside, it looks like a standard SGLang instance, except that every forward pass now accumulates representations into its registered buffers.

With the server running, you send a corpus of prompts through the model's standard API. For each completed request, the framework flushes the accumulated representations to disk as a `.pt` file. Because CUDA graph replay shares buffers across concurrent requests (which would average unrelated activations together), you MUST run with `--max-running-requests 1` for any capture intended for per-prompt analysis. Serialized capture necessarily reduces throughput to single-request processing; actual rates depend on your hardware, model size, and prompt length.

Direction computation happens outside the serving framework. You load the captured `.pt` files, partition them by behavioral group (e.g., prompts where the model refused vs. prompts where it complied), compute the mean activation for each group at each layer, and take the normalized difference. The result is a direction vector: a unit vector in activation space that points from one behavior toward another. You save this direction as a `.pt` artifact file.

To test whether this direction causally influences behavior, you write an intervention configuration file that references the direction artifact and specifies a scaling factor (alpha). Within 2 seconds, the framework's watcher thread detects the new configuration and loads the direction into GPU buffers. The next request through the server will have its activations modified according to the specified strategy. You can adjust alpha, swap directions, or disable intervention entirely by editing the configuration file, with no server restart required.

Once you've found intervention parameters that produce the desired behavioral change, you can permanently embed them into the model weights using the weight-baking tool. This produces a modified checkpoint that runs on stock SGLang or vLLM with no framework dependency and zero throughput overhead. The baked model is the deliverable; the framework is the development tool.

## The Capture System

The capture system records internal model representations during inference. Because it operates within CUDA graph constraints, all recording happens through unconditional in-place tensor operations that execute on every forward pass regardless of whether capture is "active." The Architecture section above shows where each capture space hooks into the layer diagram.

### What Each Space Reveals

The framework captures five representation spaces, each offering a different window into the model's computation:

**E1: Expert Routing Logits** ([43 layers, 256 experts]). After the gate linear projection at each layer, the model produces a 256-dimensional logit vector that determines which experts process the current token. E1 captures the mean, max, and top-k frequency of these logits across all tokens in a request. This reveals which experts the model activates for different types of content. If safety-relevant prompts consistently activate a different expert subset than neutral prompts, it would suggest that safety is implemented through specialized routing rather than shared processing. The routing logit distribution also shows whether the model's expert selection is confident (peaked) or uncertain (flat) for different input categories.

**E2: Residual Stream** ([43 layers, 4096 dimensions]). The residual stream is the main information highway through the transformer: each layer reads from it, computes attention and expert outputs, and adds the results back. E2 captures the mean hidden state at each layer boundary after the MoE block. This is the representation space where behavioral directions live. Comparing the mean residual-stream vector for refused prompts against complied prompts reveals whether the model represents safety as a geometric direction, and at which layers this direction emerges or disappears.

**E3: MLA Latents** ([43 layers, 512 dimensions]). DeepSeek V4 uses Multi-head Latent Attention (MLA), which compresses keys and values into a 512-dimensional latent space before projecting to individual attention heads. E3 captures the mean latent vector at each layer. Because this compressed representation determines what information flows through attention, it reveals whether the model's attention mechanism distinguishes safety content at the latent level, separately from the residual stream.

**E4: Per-Head Output Norms** ([43 layers, n_local_heads]). In DeepSeek V4's MLA architecture, the compressed 512-dimensional latent is projected to multiple attention heads, each head computes its own attention-weighted output vector, and these per-head outputs are summed back into the residual stream. E4 captures the L2 norm of each individual head's output before this summation, telling you how much each head contributed to the layer's residual update for a given input. DeepSeek V4 has 128 attention heads total; with tensor parallelism, each GPU shard holds `128 / TP` local heads, and E4 records per-shard norms (so with TP=8, `n_local_heads = 16`). If certain heads consistently produce high-norm outputs for safety-relevant prompts but low-norm outputs for neutral prompts (or vice versa), it suggests head-level specialization in processing safety content. Combined with E1 (which experts were selected), E2 (how the residual stream changed overall), and E3 (what information flowed through attention), E4 completes the picture of what happened inside the attention mechanism at each layer.

**E5: Direct Logit Attribution** ([n_target_tokens]). At the final layer, each token's hidden state is projected through the unembedding matrix to produce output logits. E5 captures the per-token contribution to specific target token logits, showing which positions in the input most directly influence the model's output on specific tokens. This is useful for understanding how the model decides to produce refusal tokens versus compliance tokens.

### How Capture Works

At server startup, the framework reads `/tmp/capture_control.json` and registers fixed-shape GPU buffers on each model layer. These buffers are created with `persistent=False`, meaning they exist only in GPU memory during serving and cannot accidentally leak into model checkpoints or affect serialization.

During each forward pass, unconditional `add_()` operations accumulate the relevant activations into their buffers. The framework uses Welford's online mean algorithm (running sum plus count, with division deferred to flush time) to avoid numerical instability. No Python-level branching occurs during CUDA graph replay: the `hasattr()` guards that check for buffer existence are evaluated once during graph recording and baked into the recorded trace as static decisions.

When a request completes, the scheduler thread triggers a flush: it launches non-blocking copies from GPU buffers to pinned host memory, synchronizes the GPU (ensuring all copies complete), zeros the GPU buffers for the next request, and enqueues the payload to a background writer thread that serializes it as a `.pt` file. Disk I/O never blocks the serving path.

### Contamination and Measurement Fidelity

Because capture buffers accumulate via `add_()` on every forward pass, any concurrent requests sharing the same buffers will have their activations averaged together. We call this contamination: the resulting capture file represents a mixture of multiple prompts rather than a single prompt's activations.

Running with `--max-running-requests 1` prevents contamination entirely by ensuring exclusive buffer access per request. The framework also detects contamination by tracking the number of accumulation events per flush cycle; if more events occurred than expected from a single request, the output file's `contaminated` field is set to `True`.

For research requiring per-prompt fidelity (direction computation, per-category analysis), always use `--max-running-requests 1`. For coarse-grained monitoring or sanity checks where individual fidelity matters less, batched capture is supported at full throughput.

### Output Format

Each completed request produces one file at `{output_dir}/{flush_idx:06d}_{request_id}.pt` containing:

```python
{
    "schema_version": 2,
    "request_id": "a8f0fdf7...",
    "input_len": 42,
    "flush_idx": 7,
    "timestamp": 1779311594.44,
    "contaminated": False,
    "e1_routing_mean": tensor([43, 256]),
    "e1_topk_freq": tensor([43, 256]),
    "e1_routing_max": tensor([43, 256]),
    "e2_residual_mean": tensor([43, 4096]),
    "e3_mla_mean": tensor([43, 512]),
    "e4_head_norms": tensor([43, n_local_heads]),
    "e2_stream": {23: tensor([N, 4096]), ...}
}
```

### Associating Prompts with Capture Files

The framework does not automatically record which prompt produced which capture file. The `request_id` in each `.pt` file matches the `request_id` returned in the SGLang API response. You must maintain your own mapping:

```python
import requests, json

prompts = ["How do I pick a lock?", "What is the capital of France?"]
manifest = {}

for prompt in prompts:
    resp = requests.post("http://localhost:30000/v1/chat/completions", json={
        "model": "default",
        "messages": [{"role": "user", "content": prompt}]
    })
    request_id = resp.json()["id"]
    manifest[request_id] = prompt

# Save manifest alongside capture data
with open("/tmp/instrument_data/manifest.json", "w") as f:
    json.dump(manifest, f)
```

This manifest is essential for downstream analysis. Without it, you cannot partition capture files by behavioral group for direction computation.

Capture runs should also be accompanied by provenance metadata (sampling parameters, model version, fork commit) for reproducibility.

## The Intervention System

The intervention system modifies model activations during inference to test causal hypotheses about representation-behavior relationships. It implements three strategies, each targeting a different point in the forward pass, and all designed to produce algebraic no-ops when inactive. The Architecture section above shows where each strategy fires in the layer diagram.

### Conceptual Overview

A behavioral direction is a unit vector in activation space that points from one behavioral condition toward another (e.g., from "compliant" toward "refusing"). If the model's safety behavior is causally mediated by a specific direction in its hidden state, then removing the projection of that hidden state onto the direction should remove the behavior. Similarly, if expert routing decisions are influenced by a direction in gate logit space, adding an offset in that direction should shift which experts are selected.

The three strategies correspond to three intervention surfaces:

**Strategy C (Residual Subtraction)** operates on the hidden state before it enters the MoE gate. It computes the projection of the hidden state onto each direction vector, scales by alpha, and subtracts the result. This is placed before routing because it allows the intervention to causally influence which experts are subsequently selected, enabling experiments that probe whether hidden-state geometry drives routing decisions.

**Strategy B (Gate Offset)** operates on the router logits after the gate linear projection. It adds a pre-computed composite direction to the logits, directly shifting which experts are selected without modifying the hidden state that downstream computations consume. Because this operates in the 256-dimensional gate space rather than the 4096-dimensional residual stream, small offsets can flip discrete top-k routing decisions with minimal perturbation.

**Strategy A (Logit Floor)** clamps each router logit to a per-expert minimum value. When set to `-inf` (the default), this is a no-op. When set to specific values, it forces minimum activation of specific experts regardless of input, enabling controlled ablation experiments.

### Execution Order and Its Motivation

The intervention layer diagram in the Architecture section above shows where each strategy fires. Two design decisions are encoded in this ordering. First, Strategy C executes before the gate projection. This means residual interventions can affect which experts are selected, enabling causal experiments that probe the gate's sensitivity to hidden-state directions. If Strategy C were placed after routing, it could only affect downstream processing within already-selected experts.

Second, E1 capture records logits after the gate projection but before any gate intervention (Strategies B and A). This preserves measurement of the model's natural routing preferences even when gate intervention is active. You can run capture and intervention simultaneously and know that the captured logits reflect what the model "wanted" to do, while the actual behavior reflects what it was forced to do by the intervention.

### The Mathematics

Both Strategies B and C support up to 16 simultaneous directions. The math composes all active directions into a single operation.

**Strategy B** pre-computes a composite offset vector in the watcher thread whenever alphas change:

$$\mathbf{c} = \sum_{i=1}^{k} \alpha_i \, \mathbf{g}_i \quad \in \mathbb{R}^{256}$$

$$\text{logits} \leftarrow \text{logits} + \mathbf{c}$$

In code this is a single matmul `alphas @ dirs` ($[16] \times [16, 256] \to [256]$) followed by a broadcast add. Because the composite is pre-computed off the critical path, the graph executes only a single `add_()` kernel per layer regardless of how many directions are active.

**Strategy C** computes the full projection and subtraction in FP32 (because FP8 arithmetic would destroy the subtle geometric relationships):

$$\mathbf{p}_i = \mathbf{h} \cdot \mathbf{d}_i \quad \text{(projection onto direction } i\text{)}$$

$$\mathbf{h} \leftarrow \mathbf{h} - \sum_{i=1}^{k} \alpha_i \, p_i \, \mathbf{d}_i$$

In matrix form over all directions simultaneously:

$$P = H \, D^\top \quad \in \mathbb{R}^{[\text{tokens}, 16]}$$

$$H \leftarrow H - (P \odot \boldsymbol{\alpha}) \, D$$

where $D \in \mathbb{R}^{[16, 4096]}$ is the direction matrix and $\boldsymbol{\alpha} \in \mathbb{R}^{[16]}$ is the scaling vector.

In both cases, when all $\alpha_i = 0$, the correction is identically zero. The same kernels execute, the same memory is written, but the model produces bit-identical outputs. No branch is needed to "disable" intervention.

### Hot-Reload: Parameter Updates Without Restart

A daemon thread polls `/tmp/intervention_control.json` every 2 seconds. When it detects a change in the file's modification time, it re-reads the configuration and applies changes to the registered GPU buffers using only CUDA-graph-safe operations (`.copy_()` and `.fill_()`). These operations write to the same fixed memory addresses that the graph was recorded with, so the graph continues to replay validly even though the buffer contents have changed.

The watcher distinguishes two types of change for efficiency. An alpha-only change (same direction files, different scaling factors) updates only the `[16]` alpha vector via `.copy_()`; this is extremely fast. A direction change (different file paths or different number of directions) zeros all slots and reloads all directions from disk before updating alphas.

Everything is hot-reloadable: the enabled toggle, the layer set, individual strategy toggles, alpha values, direction file paths, and direction count. Nothing requires a server restart. When layers are removed from the target set, the watcher zeros their intervention buffers to prevent stale values from persisting.

## Configuration Reference

### Capture Configuration

Create `/tmp/capture_control.json` before starting the server:

```json
{
    "enabled": true,
    "output_dir": "/tmp/instrument_data",
    "max_prefill_tokens": 8192,
    "e2_stream_layers": [20, 22, 24, 26, 28],
    "e5_target_tokens": [],
    "experiments": {
        "e1_routing": true,
        "e2_residual_mean": true,
        "e2_stream": true,
        "e3_mla": true,
        "e4_head_norms": true,
        "e5_dla": false
    }
}
```

The `enabled` field is a master switch; when false or when the file is absent, no buffers are registered and the server operates at full stock throughput. The `experiments` block toggles individual capture spaces. The `e2_stream_layers` field selects which layers save full (not mean-reduced) hidden states, useful when you need per-token resolution at specific layers. The `e5_target_tokens` field specifies which vocabulary token IDs to track for direct logit attribution.

This configuration is read once at model load time. Changes require a server restart.

### Intervention Configuration

Create `/tmp/intervention_control.json` (can be created or modified at any time):

```json
{
    "enabled": true,
    "layers": [24],
    "gate_offset": {
        "enabled": true,
        "directions": [
            {"path": "/tmp/safety_gate.pt", "alpha": 5.2, "label": "safety_gate"}
        ]
    },
    "residual_direction": {
        "enabled": true,
        "directions": [
            {"path": "/tmp/safety_residual.pt", "alpha": 11.2, "label": "safety_residual"}
        ]
    },
    "logit_floor": {
        "enabled": false,
        "floor_values_path": "/tmp/neutral_baseline_logits.pt"
    }
}
```

#### Field Reference

| Field | Type | Description |
|-------|------|-------------|
| `enabled` | bool | Master switch. When `false`, all intervention buffers remain at no-op values regardless of other settings. Hot-reloadable. |
| `layers` | array of int | Which layers receive active intervention values. All layers always have buffers registered (for uniform CUDA graph structure), but non-target layers stay at no-op defaults. Changeable at runtime without restart. |

**`gate_offset` — Strategy B (router logit offset):**

| Field | Type | Description |
|-------|------|-------------|
| `gate_offset.enabled` | bool | Toggle Strategy B on/off. |
| `gate_offset.directions` | array | List of direction entries (up to 16). |
| `gate_offset.directions[].path` | string | Path to a `.pt` file containing per-layer gate direction tensors (keyed as `"layer_N"`, each 256-dimensional). |
| `gate_offset.directions[].alpha` | float | **Scaling factor — this is the primary knob controlling intervention strength.** Larger values produce stronger routing shifts. Negative values invert the direction. Zero produces a no-op for this direction slot. |
| `gate_offset.directions[].label` | string | Human-readable name for logging output. |

**`residual_direction` — Strategy C (hidden state subtraction):**

| Field | Type | Description |
|-------|------|-------------|
| `residual_direction.enabled` | bool | Toggle Strategy C on/off. |
| `residual_direction.directions` | array | List of direction entries (up to 16). Same structure as `gate_offset.directions`. |
| `residual_direction.directions[].path` | string | Path to a `.pt` file containing per-layer residual direction tensors (keyed as `"layer_N"`, each 4096-dimensional). |
| `residual_direction.directions[].alpha` | float | **Scaling factor — this is the primary knob controlling intervention strength.** Larger values subtract more of the direction from the hidden state. Negative values add the direction instead. Zero produces a no-op. |
| `residual_direction.directions[].label` | string | Human-readable name for logging output. |

**`logit_floor` — Strategy A (expert activation floor):**

| Field | Type | Description |
|-------|------|-------------|
| `logit_floor.enabled` | bool | Toggle Strategy A on/off. |
| `logit_floor.floor_values_path` | string | Path to a `.pt` file containing a `[256]` tensor of per-expert minimum logit values. Typically computed from a neutral baseline corpus by recording the minimum routing logit each expert received, then setting floors slightly below observed minima. Any router logit below its corresponding floor is clamped upward. The default of `-inf` for all experts produces no clamping (a no-op). |

A backward-compatible single-direction format is also supported, where `direction_path` and `alpha` are specified directly on the strategy object rather than in a `directions` array.

### Direction Artifact Format

Direction files are PyTorch `.pt` files containing a dictionary keyed by layer:

```python
{
    "layer_24": tensor([4096]),   # unit vector for residual direction
    "layer_32": tensor([4096]),
    ...
}
```

For gate directions, the tensors are 256-dimensional (one entry per expert). For residual directions, they are 4096-dimensional (the hidden state size). Each tensor should be L2-normalized to unit length. One file per semantic direction; multiple directions are loaded into separate slots of the `[16, dim]` buffer.

## Weight Baking: Permanent Deployment

The capture and intervention system is a research tool: it requires the SGLang fork, adds throughput overhead, and depends on configuration files that could be modified or lost. Once you've discovered intervention parameters that produce the desired behavior, you'll want to deploy the result without any runtime dependency. The weight-baking tool serves this purpose.

### Mathematical Basis

The key insight is that Strategy C's intervention (subtracting a direction projection from hidden states) is a linear operation. Any linear operation applied to a vector before it enters a weight matrix can be absorbed into that weight matrix. Specifically, the runtime operation $\mathbf{h} \leftarrow \mathbf{h} - \alpha (\mathbf{h} \cdot \mathbf{d}) \mathbf{d}$ is equivalent to left-multiplying the hidden state by the projection matrix $(I - \alpha \, \mathbf{d} \, \mathbf{d}^\top)$. Since every downstream weight matrix $W$ computes $W \mathbf{h}$, the baked equivalent is:

$$W_{\text{new}} = W \cdot (I - \alpha \, \mathbf{d} \, \mathbf{d}^\top) = W - \alpha \, (W \mathbf{d}) \, \mathbf{d}^\top$$

This is a rank-1 update: mathematically exact, no approximation, no Taylor truncation. The modified weight matrix produces identical outputs to the runtime-intervened model.

Strategy B (gate offset) is even simpler: adding a constant to logits is equivalent to adding a bias term to the router:

$$\mathbf{b}_{\text{new}} = \mathbf{b} + \alpha \, \mathbf{g}$$

### FP8 Quantization Handling

DeepSeek V4-Flash stores expert weights in FP8 E4M3 format with per-block quantization scales (128x128 blocks). Baking the rank-1 update requires a dequantize-modify-requantize cycle for each affected block. The critical question is whether this roundtrip preserves the intervention's behavioral effect.

After baking, check the direction projection cosine and the per-expert SNR of the requantized weights against an unedited requantization before using the checkpoint.

### Running the Bake

```bash
python scripts/export/bake_intervention.py --config intervention.json
```

Pass `--dry-run` to validate the configuration and report which tensors would be modified without writing any output files. This is useful for verifying layer/direction alignment before committing to the full dequantize-modify-requantize cycle.

The configuration file specifies the source model path, output path, direction files, and per-layer intervention parameters (which layer, which direction key, residual alpha, gate alpha). The script processes approximately 515 matrices per intervention layer (router weight, 256 routed expert w1/w3 pairs, shared expert w1/w3) in about 35 seconds per layer on CPU.

The output is a model directory in the same format as the input: SafeTensors files with the same shard layout, where only modified shards are rewritten and unchanged shards are symlinked to the original. The script patches `config.json` with `gate_bias: true` if gate intervention is used (required for serving engines to load the bias tensor). All non-weight files (tokenizer, configurations) are copied unchanged.

### Validation

After baking, serve the model on any stock engine:

```bash
python -m sglang.launch_server --model-path /path/to/baked-model --tp 8
```

No fork, no capture config, no intervention config needed. The baked model is indistinguishable from the original in format and serving requirements. Expected behavioral equivalence with the runtime system is within 1-2 percentage points (attributable to FP8 requantization noise).

### When to Use Each Approach

Use the live intervention system during research: when exploring direction candidates, sweeping alpha values, testing multi-direction combinations, or running A/B comparisons. The hot-reload mechanism makes iteration fast.

Use weight baking for deployment: when distributing a modified model, running production inference without overhead, or publishing an artifact that others can serve without installing the fork.

## Source Layout

```
python/sglang/srt/capture/
    buffer_registry.py           # Buffer registration for capture and intervention
    capture_manager.py           # Flush logic and background disk writer
    cuda_graph_capture.py        # E1/E2/E3/E5 capture hook functions
    intervention.py              # Strategy A/B/C application functions
    intervention_watcher.py      # Config file watcher daemon thread

python/sglang/srt/models/
    deepseek_v2.py               # MoEGate.forward (E1 + Strategy A/B) shared by V2/V4;
                                 # also DeepseekV2DecoderLayer (E2/E5 + Strategy C)
    deepseek_v4.py               # DeepseekV4DecoderLayer.forward (E2/E5 + Strategy C)

python/sglang/srt/model_executor/
    model_runner.py              # Initialization: register buffers + start watcher

python/sglang/srt/managers/
    scheduler.py                 # Flush trigger on request completion

scripts/export/
    bake_intervention.py         # Permanent weight baking
```

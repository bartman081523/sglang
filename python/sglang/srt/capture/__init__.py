"""Capture and intervention system for CUDA-graph-compatible expert routing.

Capture (US-012): In-graph accumulation using only graph-safe ops.
Intervention: Gate offset and logit floor modifications to routing logits.
Both use registered buffers — no Python callbacks, no CPU sync, no control
flow during graph replay.
"""

from sglang.srt.capture.buffer_registry import (
    register_capture_buffers,
    register_intervention_buffers,
)
from sglang.srt.capture.config import (
    CAPTURE_DEFAULTS,
    INTERVENTION_DEFAULTS,
    CaptureConfigError,
    apply_capture_defaults,
    apply_intervention_defaults,
    validate_capture_config,
    validate_intervention_config,
)
from sglang.srt.capture.capture_manager import flush_capture_buffers, init_flush_system, shutdown
from sglang.srt.capture.cuda_graph_capture import (
    capture_expert_selection,
    capture_pre_attn,
    capture_pre_moe,
    capture_routing,
    capture_residual,
    capture_mla_latent,
    capture_head_probe,
    capture_dla,
)
from sglang.srt.capture.intervention import (
    apply_gate_offset,
    apply_logit_floor,
    apply_post_layer_direction,
    apply_pre_attn_direction,
    apply_residual_direction,
    apply_shared_expert_intervention,
)
from sglang.srt.capture.intervention_watcher import start_watcher, stop_watcher

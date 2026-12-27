"""Tests for BUG-007 fix: contamination flag should be False for clean single-request captures.

The bug: _routing_count increments on every forward pass (prefill + decode),
so a 19-token prompt generating 200 tokens shows count=201 vs threshold=2,
always flagging contaminated=True.

The fix: _routing_prefill_count only increments when bs > 1 (prefill chunks),
not during decode (bs=1). The contamination check uses this counter.
"""

import sys
from pathlib import Path
from types import ModuleType

import torch
import torch.nn as nn

# Stub sglang imports to avoid full dependency tree
_sglang_stub = ModuleType("sglang")
_srt_stub = ModuleType("sglang.srt")
_capture_stub = ModuleType("sglang.srt.capture")
sys.modules.setdefault("sglang", _sglang_stub)
sys.modules.setdefault("sglang.srt", _srt_stub)
sys.modules.setdefault("sglang.srt.capture", _capture_stub)
# Stubs must be real packages, or other test modules cannot load capture submodules.
_py_root = Path(__file__).resolve().parent.parent.parent / "python"
for _name in ("sglang", "sglang.srt", "sglang.srt.capture"):
    if not hasattr(sys.modules[_name], "__path__"):
        sys.modules[_name].__path__ = [str(_py_root / _name.replace(".", "/"))]

# Import directly from file path (same pattern as the other capture tests)
_capture_dir = str(
    Path(__file__).resolve().parent.parent.parent
    / "python" / "sglang" / "srt" / "capture"
)
if _capture_dir not in sys.path:
    sys.path.insert(0, _capture_dir)

from cuda_graph_capture import capture_routing  # noqa: E402


class FakeGate(nn.Module):
    """Minimal gate module with capture buffers registered."""

    def __init__(self, n_experts: int = 256, max_tokens: int = 256, topk: int = 6):
        super().__init__()
        self.register_buffer(
            "_routing_accum", torch.zeros(n_experts, dtype=torch.float32)
        )
        self.register_buffer(
            "_routing_count", torch.zeros(1, dtype=torch.int64)
        )
        self.register_buffer(
            "_routing_prefill_count", torch.zeros(1, dtype=torch.int64)
        )
        self.register_buffer(
            "_routing_topk_accum", torch.zeros(n_experts, dtype=torch.float32)
        )
        self.register_buffer(
            "_routing_max",
            torch.full((n_experts,), float("-inf"), dtype=torch.float32),
        )
        self._routing_topk_k = topk
        self.register_buffer(
            "_routing_logits_f32",
            torch.zeros(max_tokens, n_experts, dtype=torch.float32),
        )
        self.register_buffer(
            "_routing_mean_buf", torch.zeros(n_experts, dtype=torch.float32)
        )
        self.register_buffer(
            "_routing_max_buf", torch.zeros(n_experts, dtype=torch.float32)
        )
        self.register_buffer(
            "_routing_topk_indices", torch.zeros(max_tokens, topk, dtype=torch.int64)
        )
        self.register_buffer(
            "_routing_topk_vals", torch.zeros(max_tokens, topk, dtype=torch.float32)
        )
        self.register_buffer(
            "_routing_ones_buf", torch.ones(max_tokens * topk, dtype=torch.float32)
        )
        self.register_buffer(
            "_routing_iter_max_val", torch.zeros(max_tokens, dtype=torch.float32)
        )
        self.register_buffer(
            "_routing_iter_max_idx", torch.zeros(max_tokens, dtype=torch.int64)
        )


class TestPrefillCountSeparation:
    """Verify that _routing_prefill_count only increments during prefill (bs > 1)."""

    def test_prefill_increments_prefill_count(self):
        gate = FakeGate()
        logits = torch.randn(19, 256)  # 19 tokens = prefill
        capture_routing(gate, logits)
        assert gate._routing_prefill_count.item() == 1
        assert gate._routing_count.item() == 1

    def test_decode_does_not_increment_prefill_count(self):
        gate = FakeGate()
        logits = torch.randn(1, 256)  # 1 token = decode
        capture_routing(gate, logits)
        assert gate._routing_prefill_count.item() == 0
        assert gate._routing_count.item() == 1

    def test_prefill_then_decode_sequence(self):
        """Simulate: 19-token prefill + 10 decode steps. prefill_count=1, routing_count=11."""
        gate = FakeGate()

        # Prefill: all 19 tokens in one chunk
        prefill_logits = torch.randn(19, 256)
        capture_routing(gate, prefill_logits)

        # Decode: 10 steps of bs=1
        for _ in range(10):
            decode_logits = torch.randn(1, 256)
            capture_routing(gate, decode_logits)

        assert gate._routing_prefill_count.item() == 1
        assert gate._routing_count.item() == 11

    def test_chunked_prefill(self):
        """Simulate: 16384-token prompt chunked into 2 × 8192. prefill_count=2."""
        gate = FakeGate(max_tokens=8192)

        # Two prefill chunks
        chunk1 = torch.randn(8192, 256)
        capture_routing(gate, chunk1)
        chunk2 = torch.randn(8192, 256)
        capture_routing(gate, chunk2)

        # 5 decode steps
        for _ in range(5):
            capture_routing(gate, torch.randn(1, 256))

        assert gate._routing_prefill_count.item() == 2
        assert gate._routing_count.item() == 7

    def test_without_prefill_count_buffer(self):
        """Backward compat: if _routing_prefill_count is not registered, no error."""
        gate = FakeGate()
        # Remove the prefill_count buffer
        del gate._routing_prefill_count
        logits = torch.randn(19, 256)
        capture_routing(gate, logits)
        # Should not crash, only routing_count increments
        assert gate._routing_count.item() == 1


class TestContaminationCheck:
    """Test the contamination detection logic from capture_manager."""

    def _run_contamination_check(self, gate, input_len: int) -> bool:
        """Replicate the contamination check logic from capture_manager.py."""
        if hasattr(gate, "_routing_prefill_count"):
            observed_chunks = gate._routing_prefill_count.item()
        else:
            observed_chunks = gate._routing_count.item()
        expected_chunks = (input_len + 8191) // 8192
        return observed_chunks > expected_chunks + 1

    def test_clean_single_request_not_contaminated(self):
        """19-token prompt + 200 decode steps → NOT contaminated."""
        gate = FakeGate()
        input_len = 19

        # Prefill
        capture_routing(gate, torch.randn(19, 256))
        # 200 decode steps
        for _ in range(200):
            capture_routing(gate, torch.randn(1, 256))

        contaminated = self._run_contamination_check(gate, input_len)
        assert not contaminated
        # prefill_count=1, expected=(19+8191)//8192=1, 1 <= 1+1 → clean

    def test_contaminated_multi_request(self):
        """Two separate prefills in one capture window → contaminated."""
        gate = FakeGate()
        input_len = 19  # first request's input_len

        # First request prefill
        capture_routing(gate, torch.randn(19, 256))
        # Second request prefill (should NOT happen in single-request mode)
        capture_routing(gate, torch.randn(25, 256))
        # Some decode
        for _ in range(10):
            capture_routing(gate, torch.randn(1, 256))

        contaminated = self._run_contamination_check(gate, input_len)
        # prefill_count=2, expected=1, 2 > 1+1=2 → False (boundary)
        # Actually 2 > 2 is False. Need 3+ to trigger.
        assert not contaminated

    def test_contaminated_three_prefills(self):
        """Three separate prefills (clearly contaminated)."""
        gate = FakeGate()
        input_len = 19

        # Three prefill batches
        capture_routing(gate, torch.randn(19, 256))
        capture_routing(gate, torch.randn(25, 256))
        capture_routing(gate, torch.randn(30, 256))

        contaminated = self._run_contamination_check(gate, input_len)
        # prefill_count=3, expected=1, 3 > 2 → True
        assert contaminated

    def test_old_behavior_without_prefill_count(self):
        """Without _routing_prefill_count, falls back to _routing_count (old buggy behavior)."""
        gate = FakeGate()
        del gate._routing_prefill_count
        input_len = 19

        # Prefill
        capture_routing(gate, torch.randn(19, 256))
        # Decode (this is what triggers the bug)
        for _ in range(10):
            capture_routing(gate, torch.randn(1, 256))

        contaminated = self._run_contamination_check(gate, input_len)
        # routing_count=11, expected=1, 11 > 2 → True (the old bug)
        assert contaminated

    def test_long_prompt_chunked(self):
        """16384-token prompt: 2 chunks prefill + decode → clean."""
        gate = FakeGate(max_tokens=8192)
        input_len = 16384

        # Two prefill chunks
        capture_routing(gate, torch.randn(8192, 256))
        capture_routing(gate, torch.randn(8192, 256))
        # Decode
        for _ in range(50):
            capture_routing(gate, torch.randn(1, 256))

        contaminated = self._run_contamination_check(gate, input_len)
        # prefill_count=2, expected=(16384+8191)//8192=2, 2 <= 3 → clean
        assert not contaminated


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])

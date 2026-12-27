"""Tests for BUG-042: cross-node barrier before capture flush in multi-node TP."""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch.nn as nn

# Import capture_manager directly to avoid the full sglang init chain
_cm_path = Path(__file__).resolve().parent.parent / "python/sglang/srt/capture/capture_manager.py"
_spec = importlib.util.spec_from_file_location("capture_manager", _cm_path)
capture_manager = importlib.util.module_from_spec(_spec)
sys.modules["capture_manager"] = capture_manager
_spec.loader.exec_module(capture_manager)


class _FakeLayer(nn.Module):
    def __init__(self):
        super().__init__()


class _FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_FakeLayer()])


def _setup_model():
    """Set the capture_manager global _model so flush_capture_buffers doesn't bail."""
    capture_manager._model = _FakeModel()
    capture_manager._num_layers = 1


class TestBug042Barrier(unittest.TestCase):
    def setUp(self):
        _setup_model()

    def tearDown(self):
        capture_manager._model = None

    @mock.patch.object(capture_manager, "_flush_legacy")
    @mock.patch.object(capture_manager, "_flush_parallel")
    @mock.patch.object(capture_manager.torch, "distributed")
    def test_barrier_called_in_multinode(self, mock_dist, _mock_par, _mock_leg):
        mock_dist.is_initialized.return_value = True
        mock_dist.get_world_size.return_value = 2

        capture_manager.flush_capture_buffers(
            request_id="test-req-1", input_len=10
        )

        mock_dist.barrier.assert_called_once()

    @mock.patch.object(capture_manager, "_flush_legacy")
    @mock.patch.object(capture_manager, "_flush_parallel")
    @mock.patch.object(capture_manager.torch, "distributed")
    def test_barrier_skipped_in_singlenode(self, mock_dist, _mock_par, _mock_leg):
        mock_dist.is_initialized.return_value = True
        mock_dist.get_world_size.return_value = 1

        capture_manager.flush_capture_buffers(
            request_id="test-req-2", input_len=10
        )

        mock_dist.barrier.assert_not_called()

    @mock.patch.object(capture_manager, "_flush_legacy")
    @mock.patch.object(capture_manager, "_flush_parallel")
    @mock.patch.object(capture_manager.torch, "distributed")
    def test_barrier_skipped_when_dist_not_initialized(self, mock_dist, _mock_par, _mock_leg):
        mock_dist.is_initialized.return_value = False

        capture_manager.flush_capture_buffers(
            request_id="test-req-3", input_len=10
        )

        mock_dist.barrier.assert_not_called()


if __name__ == "__main__":
    unittest.main()

"""The intervention control snapshot request type; dependency-free so the scheduler can import it eagerly."""

from __future__ import annotations

from typing import NamedTuple


class InterventionControlSnapshot(NamedTuple):
    """TP rank 0's read of the control file, carried to every TP rank by the scheduler's request broadcast."""

    data: bytes
    sha256: str
    mtime_ns: int
    forced: bool  # the startup sync, applied during scheduler init before ready

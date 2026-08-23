"""Frame dataclass — the unit of data flowing through the pipeline."""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Frame:
    """A single video frame received from the ESP32-S3 via the Main Application."""

    frame_id: int
    """Monotonically increasing ID assigned by the ESP32-S3."""

    timestamp: float
    """Unix epoch timestamp of capture on the ESP32-S3 side."""

    jpeg_bytes: bytes
    """Raw JPEG payload."""

    received_at: float = field(default_factory=time.time)
    """Wall-clock time when the OD service received this frame."""

    @property
    def size_bytes(self) -> int:
        """Size of the JPEG payload in bytes."""
        return len(self.jpeg_bytes)

    @property
    def network_latency_ms(self) -> float:
        """Approximate network latency: capture → OD receive (milliseconds)."""
        return (self.received_at - self.timestamp) * 1000.0

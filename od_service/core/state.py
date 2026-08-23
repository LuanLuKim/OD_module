"""Shared warning state — written by worker thread, read by API thread."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

WarningLevel = Literal["SAFE", "LOW", "HIGH"]
Direction = Literal["LEFT", "CENTER", "RIGHT"]


@dataclass
class WarningState:
    """Snapshot of the OD pipeline output for the most recently processed frame."""

    level: WarningLevel = "SAFE"
    direction: Direction = "CENTER"
    class_name: str | None = None
    approaching: bool = False
    risk_score: float = 0.0
    time_to_high: float | None = None
    frame_id: int = -1
    timestamp: float = 0.0
    updated_at: float = field(default_factory=time.time)

    def to_warning_dict(self) -> dict:
        """Serialise to the canonical warning JSON schema."""
        return {
            "type": "OBSTACLE_WARNING",
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "level": self.level,
            "direction": self.direction,
            "class": self.class_name,
            "approaching": self.approaching,
            "risk_score": self.risk_score,
            "time_to_high": self.time_to_high,
        }

    def is_initialised(self) -> bool:
        """False until the first frame has been processed."""
        return self.frame_id >= 0

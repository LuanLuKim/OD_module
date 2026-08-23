"""
Cooldown Manager.

Prevents flooding the Main Application with repeated warnings at the same
level. Level *increases* always fire immediately — safety critical.
"""
from __future__ import annotations

import time
from typing import Literal

WarningLevel = Literal["SAFE", "LOW", "HIGH"]
_ORDER: dict[str, int] = {"SAFE": 0, "LOW": 1, "HIGH": 2}


class CooldownManager:
    def __init__(self, cooldown_ms: int = 2500) -> None:
        self._cooldown_s = cooldown_ms / 1000.0
        self._last_emit_at: float = 0.0
        self._last_emit_level: WarningLevel = "SAFE"

    def should_emit(self, old_level: WarningLevel, new_level: WarningLevel) -> bool:
        """
        Return True if the warning event should be dispatched.

        Policy:
        - Level increases (SAFE→LOW, LOW→HIGH, SAFE→HIGH) → always emit.
        - Level stays or decreases within cooldown window → suppress.
        - Level decreases after cooldown expires → emit.
        """
        now = time.time()
        increasing = _ORDER[new_level] > _ORDER[self._last_emit_level]

        if increasing:
            self._last_emit_at = now
            self._last_emit_level = new_level
            return True

        if now - self._last_emit_at < self._cooldown_s:
            return False  # within cooldown, suppress

        self._last_emit_at = now
        self._last_emit_level = new_level
        return True

    def reset(self) -> None:
        self._last_emit_at = 0.0
        self._last_emit_level = "SAFE"

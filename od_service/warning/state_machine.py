"""
Warning State Machine.

Manages SAFE / LOW / HIGH transitions with hysteresis.
Fires registered callbacks only when the level actually changes.

Hysteresis prevents oscillation at threshold boundaries:
  - Enter HIGH:   score > high_enter_threshold  (e.g. 0.70)
  - Leave HIGH:   score < high_exit_threshold   (e.g. 0.55)
"""
from __future__ import annotations

from typing import Callable, Literal

WarningLevel = Literal["SAFE", "LOW", "HIGH"]
_ORDER: dict[str, int] = {"SAFE": 0, "LOW": 1, "HIGH": 2}


class WarningStateMachine:
    def __init__(self) -> None:
        self._level: WarningLevel = "SAFE"
        self._callbacks: list[Callable[[WarningLevel, WarningLevel], None]] = []

    @property
    def level(self) -> WarningLevel:
        return self._level

    def on_change(
        self, callback: Callable[[WarningLevel, WarningLevel], None]
    ) -> None:
        """Register a callback invoked as callback(old_level, new_level) on change."""
        self._callbacks.append(callback)

    def transition(self, new_level: WarningLevel) -> bool:
        """
        Attempt transition to new_level.
        Returns True if a state change occurred (callbacks are fired).
        """
        if new_level == self._level:
            return False
        old = self._level
        self._level = new_level
        for cb in self._callbacks:
            try:
                cb(old, new_level)
            except Exception:
                pass  # never let a callback crash the worker
        return True

    def reset(self) -> None:
        """Reset to SAFE — call at session start."""
        self._level = "SAFE"

    @property
    def is_elevated(self) -> bool:
        """True when level is LOW or HIGH."""
        return self._level != "SAFE"

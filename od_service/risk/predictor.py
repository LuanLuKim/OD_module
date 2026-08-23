"""
Predictive Layer (Phase 6 — stub).

Estimates time_to_high from the proximity trend.
Currently returns None — will be implemented in Phase 6 once detection
and tracking are stable and calibrated.

Upgrade path
------------
Fit a linear or quadratic trend to the last N proximity_score values,
extrapolate forward to find when score crosses high_enter_threshold,
return estimated seconds at the configured processing FPS.
"""
from __future__ import annotations

from collections import deque

from ..config.settings import WarningSettings


class PredictiveLayer:
    def __init__(self, warn_cfg: WarningSettings) -> None:
        self._warn = warn_cfg

    def estimate(
        self,
        proximity_history: deque,
        fps: float = 5.0,
    ) -> float | None:
        """
        Estimate seconds until proximity_score reaches high_enter_threshold.

        Args:
            proximity_history: recent proximity scores (oldest first).
            fps: approximate frames per second being processed.

        Returns:
            Estimated seconds to HIGH, or None if trend is flat/receding/
            insufficient history or already at HIGH.

        Phase 6 TODO: implement linear extrapolation.
        """
        # TODO (Phase 6): extrapolate proximity trend
        return None

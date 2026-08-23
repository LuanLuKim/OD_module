"""
Approach Engine.

Analyses the temporal trend in bounding-box area across recent frames to
decide whether an object is approaching or receding.

Method: least-squares linear regression slope over area_history.
  slope > min_delta → approaching
  slope < 0         → receding
  |slope| small     → roughly stationary

This correctly handles both moving obstacles (slope grows rapidly) and
stationary obstacles that the user is walking toward (slope grows slowly
but consistently — e.g., a door or a parked car ahead).

Output
------
approach_score ∈ [0, 1] — normalised rate of approach.
approaching : bool.
"""
from __future__ import annotations

import numpy as np

from ..config.settings import ApproachSettings
from ..tracking.tracker import ObjectTrack

# Maximum credible area-growth per frame (fraction of frame area / frame).
# Objects growing faster than this are clamped to approach_score = 1.0.
_MAX_SLOPE: float = 0.05


class ApproachEngine:
    def __init__(self, cfg: ApproachSettings) -> None:
        self._cfg = cfg

    def score(self, track: ObjectTrack) -> tuple[float, bool]:
        """
        Return (approach_score ∈ [0, 1], approaching: bool).
        Returns (0.0, False) if the track has insufficient history.
        """
        history = list(track.area_history)
        if len(history) < 2:
            return 0.0, False

        slope = _linear_slope(history)
        approaching = slope > self._cfg.min_delta
        approach_score = float(np.clip(slope / _MAX_SLOPE, 0.0, 1.0))
        return approach_score, approaching


def _linear_slope(values: list[float]) -> float:
    """Least-squares slope of values[i] on i."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = np.arange(n, dtype=np.float32)
    ys = np.array(values, dtype=np.float32)
    x_mean, y_mean = xs.mean(), ys.mean()
    num = float(((xs - x_mean) * (ys - y_mean)).sum())
    den = float(((xs - x_mean) ** 2).sum())
    return num / den if den > 0 else 0.0

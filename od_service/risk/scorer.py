"""
Risk Scorer.

Combines corridor_overlap, proximity_score, and approach_score into a single
risk_score ∈ [0, 1] using a configurable weighted sum, then applies rule-based
overrides so that strong individual danger signals are never diluted by the
weighted average.

Rule overrides (recall-first)
------------------------------
1. High corridor_overlap AND high proximity  → force HIGH level.
2. Very fast approach (approach_score above threshold) → upgrade LOW → HIGH.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..config.settings import RiskSettings, WarningSettings

WarningLevel = Literal["SAFE", "LOW", "HIGH"]
Direction = Literal["LEFT", "CENTER", "RIGHT"]


@dataclass
class ObjectRisk:
    track_id: int
    class_name: str
    corridor_overlap: float
    proximity_score: float
    approach_score: float
    approaching: bool
    risk_score: float
    level: WarningLevel
    direction: Direction


class RiskScorer:
    def __init__(self, cfg: RiskSettings, warn_cfg: WarningSettings) -> None:
        self._cfg = cfg
        self._warn = warn_cfg

    def score(
        self,
        track_id: int,
        class_name: str,
        corridor_overlap: float,
        proximity_score: float,
        approach_score: float,
        approaching: bool,
        bbox: tuple,
        frame_w: int,
        current_level: WarningLevel = "SAFE",
    ) -> ObjectRisk:
        """Compute risk for a single tracked object."""

        # Weighted base score
        raw = (
            self._cfg.corridor_weight * corridor_overlap
            + self._cfg.proximity_weight * proximity_score
            + self._cfg.approach_weight * approach_score
        )
        risk = float(np.clip(raw, 0.0, 1.0))

        # Rule override 1: obstacle is large AND directly in path → force HIGH
        if (
            corridor_overlap >= self._cfg.high_override_corridor
            and proximity_score >= self._cfg.high_override_proximity
        ):
            risk = max(risk, self._warn.high_enter_threshold + 0.01)

        # Rule override 2: fast approach → upgrade to at least HIGH
        if approach_score >= self._cfg.approach_upgrade_threshold:
            risk = max(risk, self._warn.high_enter_threshold + 0.01)

        level = self._to_level(risk, current_level)
        direction = _direction(bbox, frame_w)

        return ObjectRisk(
            track_id=track_id,
            class_name=class_name,
            corridor_overlap=round(corridor_overlap, 4),
            proximity_score=round(proximity_score, 4),
            approach_score=round(approach_score, 4),
            approaching=approaching,
            risk_score=round(risk, 4),
            level=level,
            direction=direction,
        )

    def _to_level(self, score: float, current: WarningLevel) -> WarningLevel:
        """Apply hysteresis: different thresholds for entering vs leaving HIGH."""
        if current == "HIGH":
            if score >= self._warn.high_exit_threshold:
                return "HIGH"
            if score >= self._warn.low_threshold:
                return "LOW"
            return "SAFE"
        if current == "LOW":
            if score >= self._warn.high_enter_threshold:
                return "HIGH"
            if score >= self._warn.low_threshold:
                return "LOW"
            return "SAFE"
        # SAFE
        if score >= self._warn.high_enter_threshold:
            return "HIGH"
        if score >= self._warn.low_threshold:
            return "LOW"
        return "SAFE"


def _direction(bbox: tuple, frame_w: int, center_axis: float = 0.45) -> Direction:
    """
    Classify obstacle relative to the user's walking heading.
    Because camera is mounted on the RIGHT temple (+7-14cm offset in 120 deg FOV),
    the user's forward heading axis sits slightly to the LEFT of image center (~0.45).
    """
    x1, _, x2, _ = bbox
    cx_ratio = (x1 + x2) / 2.0 / frame_w if frame_w > 0 else center_axis
    if cx_ratio < (center_axis - 0.13):   # < 0.32
        return "LEFT"
    if cx_ratio > (center_axis + 0.13):   # > 0.58
        return "RIGHT"
    return "CENTER"

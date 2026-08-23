"""
Proximity Engine.

Estimates closeness without depth sensing using two perspective heuristics:

  1. BBox area ratio — larger bbox → occupies more of the frame → closer.
     sqrt() scaling emphasises mid-range objects to avoid saturation.

  2. BBox bottom position — lower in frame → typically closer to the camera
     due to perspective projection.

proximity_score ∈ [0, 1]:  0 = far, 1 = very close.
"""
from __future__ import annotations

import math

from ..config.settings import ProximitySettings
from ..tracking.tracker import ObjectTrack


class ProximityEngine:
    def __init__(self, cfg: ProximitySettings) -> None:
        self._cfg = cfg

    def score(self, track: ObjectTrack, frame_w: int, frame_h: int) -> float:
        """
        Return proximity_score ∈ [0, 1].
        0 = far away, 1 = very close / filling the frame.
        """
        frame_area = frame_w * frame_h
        x1, y1, x2, y2 = track.bbox

        # Heuristic 1: normalised bbox area (sqrt for perceptual scaling)
        bbox_area = (x2 - x1) * (y2 - y1)
        area_ratio = min(bbox_area / frame_area, 1.0) if frame_area > 0 else 0.0
        area_score = math.sqrt(area_ratio)

        # Heuristic 2: bottom edge position normalised to frame height
        bottom_score = min(y2 / frame_h, 1.0) if frame_h > 0 else 0.0

        return (
            self._cfg.area_weight * area_score
            + self._cfg.bottom_weight * bottom_score
        )

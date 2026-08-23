"""
Multi-object tracker.

Maintains ObjectTrack instances across frames. Each track accumulates
bbox and area history used by the Approach and Proximity engines.

Design notes
------------
- The matching step (IoU + centre distance) lives in matching.py so it
  can be replaced with Kalman-filter predictions + Hungarian assignment
  (SORT) without changing this file.
- ObjectTrack.bbox_history and area_history feed directly into the
  temporal risk analysis in risk/approach.py.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List

from ..vision.detector import Detection
from ..config.settings import TrackingSettings
from .matching import match_detections


@dataclass
class ObjectTrack:
    """State for a single tracked object."""

    track_id: int
    class_name: str
    bbox: tuple[int, int, int, int]        # latest (x1, y1, x2, y2)
    confidence: float = 0.0
    frames_seen: int = 1
    frames_missed: int = 0
    last_seen: float = field(default_factory=time.time)

    # Temporal history (capped — length set by TrackingSettings.max_age_frames)
    bbox_history: Deque[tuple] = field(default_factory=lambda: deque(maxlen=10))
    area_history: Deque[float] = field(default_factory=lambda: deque(maxlen=10))
    """Bbox area as a fraction of frame area — used by ApproachEngine."""

    def update(self, det: Detection, frame_area: int) -> None:
        """Integrate a new matched detection into this track."""
        self.bbox = det.bbox
        self.confidence = det.confidence
        self.frames_seen += 1
        self.frames_missed = 0
        self.last_seen = time.time()
        self.bbox_history.append(det.bbox)
        self.area_history.append(
            det.area / frame_area if frame_area > 0 else 0.0
        )

    def mark_missed(self) -> None:
        """Called when no detection matched this track in the current frame."""
        self.frames_missed += 1

    @property
    def is_confirmed(self) -> bool:
        """Track is considered reliable after appearing in ≥2 consecutive frames."""
        return self.frames_seen >= 2


class MultiObjectTracker:
    """
    Frame-by-frame multi-object tracker.

    Call update() once per processed frame with the current detections.
    Returns only *confirmed* tracks (seen ≥2 frames) to filter spurious detections.

    Upgrade path
    ------------
    Replace match_detections() import with a SORT implementation that:
      1. Predicts track positions with a Kalman filter before matching.
      2. Uses Hungarian algorithm (scipy.optimize.linear_sum_assignment) instead of greedy.
    ObjectTrack and the rest of the pipeline remain unchanged.
    """

    def __init__(self, cfg: TrackingSettings) -> None:
        self._cfg = cfg
        self._tracks: List[ObjectTrack] = []
        self._next_id: int = 1

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        detections: List[Detection],
        frame_w: int,
        frame_h: int,
    ) -> List[ObjectTrack]:
        """
        Match detections to existing tracks, create new tracks, age out dead ones.
        Returns the list of currently *confirmed* active tracks.
        """
        frame_area = frame_w * frame_h

        matched, unmatched_tracks, unmatched_dets = match_detections(
            self._tracks, detections, frame_w, frame_h,
            iou_threshold=self._cfg.iou_threshold,
            max_centre_dist=self._cfg.max_center_distance,
        )

        # Update matched tracks
        for ti, di in matched:
            self._tracks[ti].update(detections[di], frame_area)

        # Age unmatched tracks
        for ti in unmatched_tracks:
            self._tracks[ti].mark_missed()

        # Create new tracks for unmatched detections
        for di in unmatched_dets:
            det = detections[di]
            track = ObjectTrack(
                track_id=self._next_id,
                class_name=det.class_name,
                bbox=det.bbox,
                confidence=det.confidence,
            )
            area_ratio = det.area / frame_area if frame_area > 0 else 0.0
            track.bbox_history.append(det.bbox)
            track.area_history.append(area_ratio)
            self._tracks.append(track)
            self._next_id += 1

        # Prune dead tracks
        self._tracks = [
            t for t in self._tracks
            if t.frames_missed <= self._cfg.max_age_frames
        ]

        # Return only confirmed tracks
        return [t for t in self._tracks if t.is_confirmed]

    def reset(self) -> None:
        """Clear all tracks — call on new session."""
        self._tracks.clear()
        self._next_id = 1

    @property
    def track_count(self) -> int:
        return len(self._tracks)

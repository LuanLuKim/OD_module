"""
FrameFilter — scene-change detection before YOLO inference.

Algorithm
---------
1. Convert the incoming frame to grayscale and resize to a small thumbnail
   (default 64×48 = 3072 pixels — fast to compute, ~0.3 ms on CPU).
2. Compute the Mean Absolute Difference (MAD) between this thumbnail and
   the thumbnail of the last frame that was actually processed by YOLO.
3. If MAD < threshold → the scene has not changed enough → skip YOLO,
   return the last cached WarningState immediately.

Adaptive thresholds
-------------------
- SAFE  : high threshold — skip aggressively when nothing is happening.
- LOW   : medium threshold — stay more alert.
- HIGH  : threshold = 0 → never skip (every frame matters).

Upgrade path
------------
Teammate can replace _compute_mad() with:
  - Optical-flow magnitude (cv2.calcOpticalFlowFarneback)
  - Structural Similarity Index (SSIM)
  - Any other scene-change metric
without touching the rest of the pipeline.
"""
from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from ..config.settings import FrameFilterSettings

WarningLevel = Literal["SAFE", "LOW", "HIGH"]


class FrameFilter:
    """
    Decide whether a new frame differs enough from the last processed
    frame to justify running YOLO inference.

    Usage::

        ffilter = FrameFilter(settings.frame_filter)

        bgr = decode_jpeg(frame)
        if ffilter.should_process(bgr, current_level):
            detections = detector.detect(bgr)
            ffilter.mark_processed(bgr)   # update reference thumbnail
        else:
            # reuse last WarningState — no YOLO call needed
    """

    def __init__(self, cfg: FrameFilterSettings) -> None:
        self._cfg = cfg
        self._thumb_w, self._thumb_h = cfg.thumbnail_size  # (width, height)
        self._last_thumb: np.ndarray | None = None
        self._skipped_count: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def should_process(self, bgr: np.ndarray, level: WarningLevel = "SAFE") -> bool:
        """
        Return True if YOLO should run on this frame.

        Args:
            bgr:   Decoded BGR frame (H, W, 3).
            level: Current warning level — controls how aggressively frames are skipped.
        """
        if not self._cfg.enabled:
            return True

        threshold = self._threshold_for(level)

        # HIGH risk — never skip, too dangerous
        if threshold <= 0.0:
            return True

        # First frame — always process to populate reference
        if self._last_thumb is None:
            return True

        mad = self._compute_mad(bgr)
        should_skip = mad < threshold

        if should_skip:
            self._skipped_count += 1

        return not should_skip

    def mark_processed(self, bgr: np.ndarray) -> None:
        """
        Update the reference thumbnail AFTER the frame has been processed by YOLO.
        Must be called after each successful YOLO inference.
        """
        self._last_thumb = self._to_thumb(bgr)

    def reset(self) -> None:
        """Clear filter state — call when starting a new session."""
        self._last_thumb = None
        self._skipped_count = 0

    @property
    def skipped_count(self) -> int:
        """Total frames skipped since last reset."""
        return self._skipped_count

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _threshold_for(self, level: WarningLevel) -> float:
        if level == "HIGH":
            return self._cfg.high_mad_threshold
        if level == "LOW":
            return self._cfg.low_mad_threshold
        return self._cfg.safe_mad_threshold

    def _to_thumb(self, bgr: np.ndarray) -> np.ndarray:
        """
        Downsample to thumbnail and convert to grayscale float32.
        INTER_AREA is best for shrinking — avoids aliasing.
        """
        small = cv2.resize(
            bgr, (self._thumb_w, self._thumb_h), interpolation=cv2.INTER_AREA
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return gray.astype(np.float32)

    def _compute_mad(self, bgr: np.ndarray) -> float:
        """
        Mean Absolute Difference between current and last thumbnail.
        Range: [0, 255]. Higher = more scene change.
        ~0.3 ms on CPU for a 64×48 thumbnail.
        """
        thumb = self._to_thumb(bgr)
        return float(np.mean(np.abs(thumb - self._last_thumb)))

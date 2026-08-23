"""
Corridor Engine (with Camera Mounting Offset & Parallax Compensation).

Models the walkable path directly ahead of the user as an adaptive trapezoid.
Because the camera is mounted on the RIGHT side of the glasses (offset by ~7-14cm),
the user's walking path in the image shifts to the LEFT as objects get closer
(near-field parallax).

Top of frame (Far field)   : Corridor is centered [left_ratio_top, right_ratio_top]
Bottom of frame (Near field): Corridor shifts left [left_ratio_bottom, right_ratio_bottom]
"""
from __future__ import annotations

from ..config.settings import CorridorSettings
from ..tracking.tracker import ObjectTrack


class CorridorEngine:
    """
    Trapezoid walking corridor with parallax compensation for right-mounted cameras.
    Computes what fraction of a detection bbox overlaps with the user's path.
    """

    def __init__(self, cfg: CorridorSettings) -> None:
        self._cfg = cfg

    def get_corridor_bounds(self, y_pixel: float, frame_w: int, frame_h: int) -> tuple[int, int]:
        """
        Calculates (cx1, cx2) horizontal boundaries of the corridor at vertical height y_pixel.
        y_pixel = 0 (top/far field) -> top ratios.
        y_pixel = frame_h (bottom/near field) -> bottom ratios (shifted left).
        """
        v = min(max(y_pixel / max(1, frame_h), 0.0), 1.0)
        left_ratio = self._cfg.left_ratio_top + v * (self._cfg.left_ratio_bottom - self._cfg.left_ratio_top)
        right_ratio = self._cfg.right_ratio_top + v * (self._cfg.right_ratio_bottom - self._cfg.right_ratio_top)

        cx1 = int(left_ratio * frame_w)
        cx2 = int(right_ratio * frame_w)
        return cx1, cx2

    def overlap(self, track: ObjectTrack, frame_w: int, frame_h: int) -> float:
        """
        Fraction of the detection bbox that lies inside the corridor.
        Returns corridor_overlap ∈ [0, 1].
        0 = completely outside path, 1 = fully in walking path.
        """
        x1, y1, x2, y2 = track.bbox
        bbox_area = (x2 - x1) * (y2 - y1)
        if bbox_area <= 0:
            return 0.0

        # Evaluate corridor boundaries at object's vertical center/bottom
        y_center = (y1 + y2) / 2.0
        cx1, cx2 = self.get_corridor_bounds(y_center, frame_w, frame_h)

        # Intersection
        ix1 = max(x1, cx1)
        ix2 = min(x2, cx2)
        iy1, iy2 = y1, y2

        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0

        intersection = (ix2 - ix1) * (iy2 - iy1)
        return intersection / bbox_area

    def in_corridor(self, track: ObjectTrack, frame_w: int, frame_h: int) -> bool:
        """Return True if the track overlaps the corridor by at least min_overlap."""
        return self.overlap(track, frame_w, frame_h) >= self._cfg.min_overlap

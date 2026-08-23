"""
Matching utilities for the multi-object tracker.

Uses a greedy combination of IoU and normalised centre-distance to associate
current detections to existing tracks. The interface is designed so that the
greedy pass can later be replaced with Hungarian-algorithm matching (for SORT)
without changing tracker.py.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..vision.detector import Detection


def iou(a: tuple, b: tuple) -> float:
    """Intersection-over-Union of two (x1,y1,x2,y2) bounding boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def centre_distance(a: tuple, b: tuple, frame_diag: float) -> float:
    """
    Normalised centre distance: 0 = same centre, 1 = frame-diagonal apart.
    Resolution-independent because we divide by the frame diagonal.
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ca = ((ax1 + ax2) / 2.0, (ay1 + ay2) / 2.0)
    cb = ((bx1 + bx2) / 2.0, (by1 + by2) / 2.0)
    dist = ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5
    return dist / frame_diag if frame_diag > 0 else 1.0


def match_detections(
    tracks: list,                   # List[ObjectTrack]
    detections: List[Detection],
    frame_w: int,
    frame_h: int,
    iou_threshold: float = 0.30,
    max_centre_dist: float = 0.20,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    Greedily associate detections to tracks.

    A detection is a candidate match for a track if:
      - same class name, AND
      - IoU > iou_threshold  OR  normalised centre_distance < max_centre_dist

    Returns
    -------
    matched          : list of (track_idx, detection_idx) pairs
    unmatched_tracks : track indices with no matching detection
    unmatched_dets   : detection indices with no matching track
    """
    if not tracks or not detections:
        return [], list(range(len(tracks))), list(range(len(detections)))

    diag = (frame_w ** 2 + frame_h ** 2) ** 0.5
    n_t, n_d = len(tracks), len(detections)

    # Cost matrix: lower = better match.  1e9 = no valid match.
    cost = np.full((n_t, n_d), fill_value=1e9, dtype=np.float64)
    for ti, track in enumerate(tracks):
        for di, det in enumerate(detections):
            if det.class_name != track.class_name:
                continue
            iou_score = iou(track.bbox, det.bbox)
            cd = centre_distance(track.bbox, det.bbox, diag)
            if iou_score >= iou_threshold or cd <= max_centre_dist:
                # Composite cost: lower is better match
                cost[ti, di] = (1.0 - iou_score) + cd

    # Greedy assignment: sort all candidate pairs by cost, match best first
    used_t: set[int] = set()
    used_d: set[int] = set()
    matched: List[Tuple[int, int]] = []

    valid = np.argwhere(cost < 1e8)
    if len(valid) > 0:
        order = np.argsort(cost[valid[:, 0], valid[:, 1]])
        for idx in order:
            ti, di = int(valid[idx, 0]), int(valid[idx, 1])
            if ti in used_t or di in used_d:
                continue
            matched.append((ti, di))
            used_t.add(ti)
            used_d.add(di)

    unmatched_tracks = [i for i in range(n_t) if i not in used_t]
    unmatched_dets = [i for i in range(n_d) if i not in used_d]
    return matched, unmatched_tracks, unmatched_dets

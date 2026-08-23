"""
Post-processing: confidence filtering + class allowlist + NMS.

NMS is performed explicitly here (not delegated to YOLO's built-in output)
so we have full control over thresholds for recall-first tuning.
"""
from __future__ import annotations

from typing import List, Set

from .detector import Detection


def filter_detections(
    detections: List[Detection],
    confidence_threshold: float,
    allowed_classes: Set[str],
) -> List[Detection]:
    """
    Remove detections below the confidence threshold or outside the allowed class set.
    """
    return [
        d for d in detections
        if d.confidence >= confidence_threshold and d.class_name in allowed_classes
    ]


def nms(detections: List[Detection], iou_threshold: float = 0.45) -> List[Detection]:
    """
    Class-aware Non-Maximum Suppression.
    Processes each class independently so detections of different
    classes are never suppressed against each other.
    """
    if not detections:
        return []

    by_class: dict[str, List[Detection]] = {}
    for d in detections:
        by_class.setdefault(d.class_name, []).append(d)

    kept: List[Detection] = []
    for class_dets in by_class.values():
        kept.extend(_nms_single_class(class_dets, iou_threshold))
    return kept


def _nms_single_class(
    dets: List[Detection], iou_threshold: float
) -> List[Detection]:
    """Greedy NMS for a single class — highest confidence first."""
    dets = sorted(dets, key=lambda d: d.confidence, reverse=True)
    kept: List[Detection] = []
    while dets:
        best = dets.pop(0)
        kept.append(best)
        dets = [d for d in dets if _iou(best.bbox, d.bbox) < iou_threshold]
    return kept


def _iou(a: tuple, b: tuple) -> float:
    """Intersection-over-Union for two (x1,y1,x2,y2) bounding boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

"""
Phase 1 tests — YOLO11n detector.

Tests that can run without a real model use a monkey-patched session.
The benchmark test requires the actual ONNX file.
"""
from __future__ import annotations

import pytest

from od_service.vision.detector import Detection
from od_service.vision.postprocess import filter_detections, nms, _iou


# ---------------------------------------------------------------------------
# postprocess unit tests (no model needed)
# ---------------------------------------------------------------------------

class TestIoU:
    def test_identical_boxes(self):
        assert _iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)

    def test_no_overlap(self):
        assert _iou((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0)

    def test_partial_overlap(self):
        score = _iou((0, 0, 10, 10), (5, 5, 15, 15))
        assert 0.0 < score < 1.0


class TestNMS:
    def _det(self, conf, bbox, cls="person"):
        return Detection(class_id=0, class_name=cls, confidence=conf, bbox=bbox)

    def test_removes_duplicate(self):
        dets = [
            self._det(0.9, (0, 0, 100, 100)),
            self._det(0.6, (5, 5, 105, 105)),   # high IoU with first
        ]
        result = nms(dets, iou_threshold=0.45)
        assert len(result) == 1
        assert result[0].confidence == pytest.approx(0.9)

    def test_keeps_different_classes(self):
        dets = [
            self._det(0.9, (0, 0, 100, 100), "person"),
            self._det(0.8, (0, 0, 100, 100), "chair"),  # same bbox, different class
        ]
        result = nms(dets, iou_threshold=0.45)
        assert len(result) == 2

    def test_empty_input(self):
        assert nms([], iou_threshold=0.45) == []


class TestFilterDetections:
    def _det(self, conf, cls):
        return Detection(class_id=0, class_name=cls, confidence=conf, bbox=(0, 0, 10, 10))

    def test_filters_low_confidence(self):
        dets = [self._det(0.10, "person"), self._det(0.30, "person")]
        result = filter_detections(dets, 0.25, {"person"})
        assert len(result) == 1
        assert result[0].confidence == pytest.approx(0.30)

    def test_filters_non_obstacle_class(self):
        dets = [self._det(0.90, "airplane"), self._det(0.90, "person")]
        result = filter_detections(dets, 0.25, {"person"})
        assert len(result) == 1
        assert result[0].class_name == "person"

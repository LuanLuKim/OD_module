"""Unit tests for the risk layer."""
from __future__ import annotations

import pytest
from collections import deque

from od_service.config.settings import (
    CorridorSettings, ProximitySettings, ApproachSettings,
    RiskSettings, WarningSettings,
)
from od_service.risk.corridor import CorridorEngine
from od_service.risk.proximity import ProximityEngine
from od_service.risk.approach import ApproachEngine
from od_service.risk.scorer import RiskScorer
from od_service.tracking.tracker import ObjectTrack


def _make_track(bbox, area_history=None) -> ObjectTrack:
    t = ObjectTrack(track_id=1, class_name="person", bbox=bbox, frames_seen=3)
    if area_history:
        t.area_history = deque(area_history, maxlen=10)
    return t


FRAME_W, FRAME_H = 640, 480


class TestCorridorEngine:
    def setup_method(self):
        self.engine = CorridorEngine(CorridorSettings(
            left_ratio_top=0.20, right_ratio_top=0.80,
            left_ratio_bottom=0.20, right_ratio_bottom=0.80
        ))

    def test_fully_inside(self):
        track = _make_track((200, 100, 400, 300))  # centre, well inside corridor
        assert self.engine.overlap(track, FRAME_W, FRAME_H) == pytest.approx(1.0)

    def test_fully_outside(self):
        track = _make_track((0, 100, 50, 300))     # far left — outside 20% left margin
        assert self.engine.overlap(track, FRAME_W, FRAME_H) == pytest.approx(0.0)

    def test_partial_overlap(self):
        # bbox from x=0 to x=200 — corridor starts at 0.20*640=128
        # intersection width = 200-128 = 72, bbox width = 200
        track = _make_track((0, 100, 200, 300))
        score = self.engine.overlap(track, FRAME_W, FRAME_H)
        assert 0.0 < score < 1.0


class TestProximityEngine:
    def setup_method(self):
        self.engine = ProximityEngine(ProximitySettings(area_weight=0.6, bottom_weight=0.4))

    def test_large_bottom_bbox_high_score(self):
        # Large box at bottom of frame → high proximity
        track = _make_track((100, 300, 500, 480))
        score = self.engine.score(track, FRAME_W, FRAME_H)
        assert score > 0.5

    def test_tiny_top_bbox_low_score(self):
        # Tiny box at top of frame → low proximity
        track = _make_track((310, 10, 330, 30))
        score = self.engine.score(track, FRAME_W, FRAME_H)
        assert score < 0.3

    def test_score_in_range(self):
        track = _make_track((0, 0, FRAME_W, FRAME_H))
        score = self.engine.score(track, FRAME_W, FRAME_H)
        assert 0.0 <= score <= 1.0


class TestApproachEngine:
    def setup_method(self):
        self.engine = ApproachEngine(ApproachSettings(history_frames=6, min_delta=0.005))

    def test_growing_area_is_approaching(self):
        track = _make_track((0, 0, 50, 50), area_history=[0.01, 0.02, 0.04, 0.07, 0.11])
        score, approaching = self.engine.score(track)
        assert approaching is True
        assert score > 0.0

    def test_flat_area_not_approaching(self):
        track = _make_track((0, 0, 50, 50), area_history=[0.05, 0.05, 0.05, 0.05, 0.05])
        score, approaching = self.engine.score(track)
        assert approaching is False

    def test_shrinking_area_not_approaching(self):
        track = _make_track((0, 0, 50, 50), area_history=[0.10, 0.08, 0.05, 0.03, 0.01])
        score, approaching = self.engine.score(track)
        assert approaching is False

    def test_insufficient_history(self):
        track = _make_track((0, 0, 50, 50), area_history=[0.05])
        score, approaching = self.engine.score(track)
        assert score == 0.0
        assert approaching is False


class TestRiskScorer:
    def setup_method(self):
        warn = WarningSettings(
            low_threshold=0.40, high_enter_threshold=0.70,
            high_exit_threshold=0.55, cooldown_ms=2500,
        )
        self.scorer = RiskScorer(RiskSettings(), warn)

    def test_safe_when_all_low(self):
        result = self.scorer.score(
            track_id=1, class_name="person",
            corridor_overlap=0.1, proximity_score=0.1, approach_score=0.0,
            approaching=False, bbox=(300, 10, 320, 30), frame_w=FRAME_W,
        )
        assert result.level == "SAFE"

    def test_high_on_override(self):
        # Both corridor and proximity above override thresholds → force HIGH
        result = self.scorer.score(
            track_id=1, class_name="person",
            corridor_overlap=0.80, proximity_score=0.75, approach_score=0.0,
            approaching=False, bbox=(300, 200, 400, 400), frame_w=FRAME_W,
        )
        assert result.level == "HIGH"

    def test_direction_left(self):
        result = self.scorer.score(
            track_id=1, class_name="person",
            corridor_overlap=0.0, proximity_score=0.0, approach_score=0.0,
            approaching=False, bbox=(0, 0, 100, 100), frame_w=FRAME_W,
        )
        assert result.direction == "LEFT"

    def test_direction_right(self):
        result = self.scorer.score(
            track_id=1, class_name="person",
            corridor_overlap=0.0, proximity_score=0.0, approach_score=0.0,
            approaching=False, bbox=(500, 0, 640, 100), frame_w=FRAME_W,
        )
        assert result.direction == "RIGHT"

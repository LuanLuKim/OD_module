"""
ODPipeline — orchestrates the full per-frame processing pipeline.

Frame → Validate → Decode → FrameFilter → YOLO → Postprocess
      → Tracker → Corridor + Proximity + Approach
      → RiskScorer (per object) → pick worst object
      → PredictiveLayer → WarningStateMachine → CooldownManager
      → WarningState
"""
from __future__ import annotations

import logging
import time
from typing import List, Optional

from ..config.settings import Settings
from ..core.state import WarningState
from ..monitoring.metrics import Metrics
from ..risk.approach import ApproachEngine
from ..risk.corridor import CorridorEngine
from ..risk.predictor import PredictiveLayer
from ..risk.proximity import ProximityEngine
from ..risk.scorer import ObjectRisk, RiskScorer
from ..tracking.tracker import MultiObjectTracker, ObjectTrack
from ..transport.frame import Frame
from ..transport.frame_filter import FrameFilter
from ..transport.protocol import decode_jpeg, validate_frame
from ..vision.model import YOLO11nDetector
from ..vision.postprocess import filter_detections, nms
from ..warning.debounce import CooldownManager
from ..warning.state_machine import WarningStateMachine

logger = logging.getLogger(__name__)


class ODPipeline:
    """
    Stateful pipeline. One instance per OD session.
    Must be called from a single worker thread only.
    """

    def __init__(self, settings: Settings, metrics: Metrics) -> None:
        cfg = settings
        self._allowed_classes = set(cfg.obstacle_classes)
        self._conf_threshold = cfg.model.confidence_threshold
        self._nms_iou = cfg.model.nms_iou_threshold

        self._detector = YOLO11nDetector(cfg.model)
        self._frame_filter = FrameFilter(cfg.frame_filter)
        self._tracker = MultiObjectTracker(cfg.tracking)
        self._corridor = CorridorEngine(cfg.corridor)
        self._proximity = ProximityEngine(cfg.proximity)
        self._approach = ApproachEngine(cfg.approach)
        self._scorer = RiskScorer(cfg.risk, cfg.warning)
        self._predictor = PredictiveLayer(cfg.warning)
        self._state_machine = WarningStateMachine()
        self._cooldown = CooldownManager(cfg.warning.cooldown_ms)
        self._metrics = metrics
        self._last_state: WarningState = WarningState()

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def warmup(self) -> None:
        """Warm up YOLO — run once at startup."""
        self._detector.warmup()

    def process(self, frame: Frame) -> WarningState:
        """
        Run the full pipeline on one frame.
        This method is NOT thread-safe — call from the worker thread only.
        """
        t_start = time.perf_counter()

        # 1. Validate
        try:
            validate_frame(frame)
        except ValueError as exc:
            logger.warning("Dropped invalid frame %d: %s", frame.frame_id, exc)
            return self._stale_state(frame)

        # 2. Decode JPEG
        bgr = decode_jpeg(frame)
        frame_h, frame_w = bgr.shape[:2]

        # 3. Frame filter — skip expensive YOLO if scene is unchanged
        current_level = self._state_machine.level
        if not self._frame_filter.should_process(bgr, current_level):
            self._metrics.record_filtered()
            if self._last_state.is_initialised():
                return WarningState(
                    level=self._last_state.level,
                    direction=self._last_state.direction,
                    class_name=self._last_state.class_name,
                    approaching=self._last_state.approaching,
                    risk_score=self._last_state.risk_score,
                    time_to_high=self._last_state.time_to_high,
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    updated_at=time.time(),
                )
            return self._stale_state(frame)

        # 4. YOLO inference
        t_infer = time.perf_counter()
        raw_dets = self._detector.detect(bgr)
        infer_ms = (time.perf_counter() - t_infer) * 1000.0
        self._metrics.record_inference(infer_ms)

        # Mark frame processed in filter AFTER successful YOLO
        self._frame_filter.mark_processed(bgr)

        # 5. Postprocess
        dets = filter_detections(raw_dets, self._conf_threshold, self._allowed_classes)
        dets = nms(dets, self._nms_iou)

        # 6. Tracker
        tracks = self._tracker.update(dets, frame_w, frame_h)

        # 7. Score every confirmed track
        best: Optional[ObjectRisk] = None
        best_track: Optional[ObjectTrack] = None

        for track in tracks:
            corr = self._corridor.overlap(track, frame_w, frame_h)
            prox = self._proximity.score(track, frame_w, frame_h)
            appr, approaching = self._approach.score(track)

            risk = self._scorer.score(
                track_id=track.track_id,
                class_name=track.class_name,
                corridor_overlap=corr,
                proximity_score=prox,
                approach_score=appr,
                approaching=approaching,
                bbox=track.bbox,
                frame_w=frame_w,
                current_level=current_level,
            )

            if best is None or risk.risk_score > best.risk_score:
                best = risk
                best_track = track

        # 8. New warning level
        new_level = best.level if best is not None else "SAFE"

        # 9. Predictive layer
        time_to_high: Optional[float] = None
        if best_track is not None:
            time_to_high = self._predictor.estimate(best_track.area_history)

        # 10. State machine
        old_level = self._state_machine.level
        self._state_machine.transition(new_level)

        # 11. Cooldown (reserved for future event dispatch)
        _emit = self._cooldown.should_emit(old_level, new_level)

        # 12. Build and return WarningState
        state = WarningState(
            level=new_level,
            direction=best.direction if best else "CENTER",
            class_name=best.class_name if best else None,
            approaching=best.approaching if best else False,
            risk_score=best.risk_score if best else 0.0,
            time_to_high=time_to_high,
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            updated_at=time.time(),
        )
        self._last_state = state

        total_ms = (time.perf_counter() - t_start) * 1000.0
        self._metrics.record_processed(level=new_level, total_ms=total_ms)
        return state

    def reset(self) -> None:
        """Reset all stateful components — call at session start."""
        self._tracker.reset()
        self._state_machine.reset()
        self._cooldown.reset()
        self._frame_filter.reset()
        self._last_state = WarningState()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _stale_state(self, frame: Optional[Frame] = None) -> WarningState:
        """Return a minimal state reflecting the current machine level."""
        return WarningState(
            level=self._state_machine.level,
            frame_id=frame.frame_id if frame else -1,
            timestamp=frame.timestamp if frame else 0.0,
            updated_at=time.time(),
        )

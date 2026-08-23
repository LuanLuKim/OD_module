"""Integration tests for ODPipeline with a mocked detector."""
from __future__ import annotations

import cv2
import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from od_service.config.settings import load_settings
from od_service.core.pipeline import ODPipeline
from od_service.monitoring.metrics import Metrics
from od_service.transport.frame import Frame
from od_service.vision.detector import Detection


def _create_jpeg_bytes(w=640, h=480, color=(128, 128, 128)) -> bytes:
    img = np.full((h, w, 3), color, dtype=np.uint8)
    success, buf = cv2.imencode(".jpg", img)
    assert success
    return buf.tobytes()


class TestODPipeline:
    @patch("od_service.core.pipeline.YOLO11nDetector")
    def test_pipeline_flow(self, mock_detector_cls):
        mock_detector = MagicMock()
        mock_detector.detect.return_value = [
            Detection(
                class_id=0,
                class_name="person",
                confidence=0.85,
                bbox=(200, 150, 440, 450),
            )
        ]
        mock_detector_cls.return_value = mock_detector

        settings = load_settings("configs/od.yaml")
        # Disable frame filter or let it run
        metrics = Metrics()
        pipeline = ODPipeline(settings, metrics)

        # Frame 1: initial detection
        jpeg_data1 = _create_jpeg_bytes(640, 480, color=(100, 100, 100))
        frame1 = Frame(frame_id=1, timestamp=1000.0, jpeg_bytes=jpeg_data1)
        state1 = pipeline.process(frame1)
        assert state1.frame_id == 1

        # Frame 2: changed scene to pass frame filter and confirm the track (seen >= 2)
        jpeg_data2 = _create_jpeg_bytes(640, 480, color=(180, 180, 180))
        frame2 = Frame(frame_id=2, timestamp=1000.2, jpeg_bytes=jpeg_data2)
        state2 = pipeline.process(frame2)

        assert state2.frame_id == 2
        assert state2.class_name == "person"
        assert state2.level in ["LOW", "HIGH"]
        assert state2.direction == "CENTER"

        # Frame 3: identical to Frame 2 -> filtered by FrameFilter -> returns cached state with frame_id=3
        frame3 = Frame(frame_id=3, timestamp=1000.4, jpeg_bytes=jpeg_data2)
        state3 = pipeline.process(frame3)
        assert state3.frame_id == 3
        assert state3.class_name == "person"
        assert state3.level == state2.level

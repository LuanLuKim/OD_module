"""
ODService — the top-level coordinator.

Owns:
  - The latest-frame slot (size = 1)
  - The OD worker thread
  - The shared WarningState

The API thread calls submit_frame() and get_state(); only the worker
thread calls ODPipeline.process().
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Optional

from ..config.settings import Settings
from ..core.pipeline import ODPipeline
from ..core.state import WarningState
from ..monitoring.metrics import Metrics
from ..transport.frame import Frame

logger = logging.getLogger(__name__)


class ODService:
    def __init__(self, settings: Settings) -> None:
        self._metrics = Metrics()
        self._pipeline = ODPipeline(settings, self._metrics)
        self._settings = settings

        # Latest-frame slot (size = 1)
        self._latest_frame: Optional[Frame] = None
        self._frame_lock = threading.Lock()
        self._frame_event = threading.Event()

        # Shared warning state
        self._state = WarningState()
        self._state_lock = threading.Lock()

        self._worker: Optional[threading.Thread] = None
        self._running = False
        self._start_time = time.time()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Load model and start background worker thread."""
        logger.info("Warming up YOLO model…")
        self._pipeline.warmup()
        logger.info("Model ready.")

        self._running = True
        self._worker = threading.Thread(
            target=self._worker_loop, name="od-worker", daemon=True
        )
        self._worker.start()
        logger.info("OD worker thread started.")

    def stop(self) -> None:
        """Signal the worker to stop and wait for it to finish."""
        self._running = False
        self._frame_event.set()          # unblock the worker if it is waiting
        if self._worker is not None:
            self._worker.join(timeout=5.0)
        logger.info("OD service stopped.")

    # ------------------------------------------------------------------
    # Frame ingestion — called from API thread
    # ------------------------------------------------------------------

    def submit_frame(self, frame: Frame) -> WarningState:
        """
        Place frame in the latest-frame slot (non-blocking).
        If a frame is already waiting, it is discarded (freshness over completeness).
        Returns the last processed WarningState immediately.
        """
        self._metrics.record_received()
        with self._frame_lock:
            if self._latest_frame is not None:
                self._metrics.record_dropped()
            self._latest_frame = frame
        self._frame_event.set()
        return self.get_state()

    # ------------------------------------------------------------------
    # State access — called from API thread
    # ------------------------------------------------------------------

    def get_state(self) -> WarningState:
        """Return a copy of the latest WarningState (thread-safe)."""
        with self._state_lock:
            s = self._state
            return WarningState(
                level=s.level,
                direction=s.direction,
                class_name=s.class_name,
                approaching=s.approaching,
                risk_score=s.risk_score,
                time_to_high=s.time_to_high,
                frame_id=s.frame_id,
                timestamp=s.timestamp,
                updated_at=s.updated_at,
            )

    def get_metrics(self) -> dict:
        return self._metrics.snapshot()

    def is_alive(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def uptime(self) -> float:
        return time.time() - self._start_time

    # ------------------------------------------------------------------
    # Worker loop — runs in background thread
    # ------------------------------------------------------------------

    def _worker_loop(self) -> None:
        logger.info("Worker loop running.")
        while self._running:
            # Block until a frame arrives (or shutdown)
            self._frame_event.wait()
            self._frame_event.clear()

            if not self._running:
                break

            # Grab latest frame
            with self._frame_lock:
                frame = self._latest_frame
                self._latest_frame = None

            if frame is None:
                continue

            # Process
            try:
                new_state = self._pipeline.process(frame)
                with self._state_lock:
                    self._state = new_state
            except Exception:
                logger.exception(
                    "Unhandled exception in pipeline (frame_id=%d)", frame.frame_id
                )

        logger.info("Worker loop exited.")

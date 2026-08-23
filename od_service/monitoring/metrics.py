"""Lightweight metrics collector for the OD worker thread."""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Literal

import numpy as np

WarningLevel = Literal["SAFE", "LOW", "HIGH"]


class Metrics:
    """Thread-safe metrics collector."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._start = time.time()

        self._recv = 0
        self._processed = 0
        self._dropped = 0
        self._filtered = 0

        # Rolling windows for FPS (timestamps of recent events)
        self._recv_ts: deque[float] = deque(maxlen=100)
        self._proc_ts: deque[float] = deque(maxlen=100)

        # Latency samples (milliseconds)
        self._infer_ms: deque[float] = deque(maxlen=100)
        self._total_ms: deque[float] = deque(maxlen=100)

        self._current_level: WarningLevel = "SAFE"

    # ------------------------------------------------------------------
    # Recording methods (called from worker / API threads)
    # ------------------------------------------------------------------

    def record_received(self) -> None:
        with self._lock:
            self._recv += 1
            self._recv_ts.append(time.time())

    def record_dropped(self) -> None:
        with self._lock:
            self._dropped += 1

    def record_filtered(self) -> None:
        with self._lock:
            self._filtered += 1

    def record_inference(self, ms: float) -> None:
        with self._lock:
            self._infer_ms.append(ms)

    def record_processed(self, level: WarningLevel, total_ms: float) -> None:
        with self._lock:
            self._processed += 1
            self._total_ms.append(total_ms)
            self._current_level = level
            self._proc_ts.append(time.time())

    # ------------------------------------------------------------------
    # Snapshot (called from API thread)
    # ------------------------------------------------------------------

    def snapshot(self) -> dict:
        """Return a JSON-serialisable metrics snapshot."""
        with self._lock:
            now = time.time()
            window = 5.0  # measure FPS over last 5 seconds

            fps_recv = sum(1 for t in self._recv_ts if now - t < window) / window
            fps_proc = sum(1 for t in self._proc_ts if now - t < window) / window

            def pct(data: deque, p: int) -> float:
                return round(float(np.percentile(list(data), p)), 2) if data else 0.0

            return {
                "fps_received": round(fps_recv, 2),
                "fps_processed": round(fps_proc, 2),
                "frames_received": self._recv,
                "frames_processed": self._processed,
                "frames_dropped": self._dropped,
                "frames_filtered": self._filtered,
                "inference_latency_ms": {
                    "p50": pct(self._infer_ms, 50),
                    "p95": pct(self._infer_ms, 95),
                    "p99": pct(self._infer_ms, 99),
                },
                "total_latency_ms": {
                    "p50": pct(self._total_ms, 50),
                    "p95": pct(self._total_ms, 95),
                },
                "current_level": self._current_level,
                "uptime_seconds": round(now - self._start, 1),
            }

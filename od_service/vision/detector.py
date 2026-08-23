"""Abstract Detector interface — swap YOLO variants without touching Risk Engine."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class Detection:
    """Raw output from the detection model for a single object."""

    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]
    """Bounding box in pixel coordinates: (x1, y1, x2, y2)."""

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class Detector(ABC):
    """
    Abstract detector base.
    All concrete detectors must implement detect() and warmup().
    """

    @abstractmethod
    def detect(self, image: np.ndarray) -> List[Detection]:
        """
        Run detection on a BGR numpy array.
        Returns raw detections (before confidence filtering or NMS).
        """
        ...

    @abstractmethod
    def warmup(self) -> None:
        """
        Run a dummy inference to warm up the model.
        Call once at service startup to avoid cold-start latency.
        """
        ...

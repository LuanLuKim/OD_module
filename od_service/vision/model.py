"""
YOLO11n ONNX Runtime detector.

Input  : BGR np.ndarray (any resolution — letterboxed internally)
Output : List[Detection] (raw, before confidence filtering)

Export command (run once)::

    pip install ultralytics
    yolo export model=yolo11n.pt format=onnx imgsz=640
    # Move yolo11n.onnx → od_service/models/yolo11n.onnx

Output tensor format (YOLOv8/YOLO11 convention)::

    shape: [1, 4 + num_classes, num_anchors]
    [:, :4, :]  = cx, cy, w, h  (absolute pixels in the resized/padded space)
    [:, 4:, :]  = per-class confidence scores (no separate objectness score)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import List

# On Windows, automatically register CUDA DLLs bundled with torch (cublas, cudnn)
if sys.platform == "win32":
    try:
        import torch
        torch_lib = Path(torch.__file__).parent / "lib"
        if torch_lib.exists():
            os.add_dll_directory(str(torch_lib))
            # Also append to PATH as fallback for older Windows loaders
            os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass

import cv2
import numpy as np
import onnxruntime as ort

from .detector import Detector, Detection
from ..config.settings import ModelSettings

# COCO 80-class label map
COCO_CLASSES: List[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]


class YOLO11nDetector(Detector):
    """
    YOLO11n (or YOLOv8n — same ONNX format) via ONNX Runtime.
    Automatically uses CUDA if available, otherwise falls back to CPU.
    """

    def __init__(self, cfg: ModelSettings) -> None:
        model_path = Path(cfg.path)
        if not model_path.is_absolute():
            root = Path(__file__).resolve().parent.parent.parent
            candidate = root / model_path
            if candidate.exists():
                model_path = candidate

        if not model_path.exists():
            raise FileNotFoundError(
                f"ONNX model not found at '{model_path}'.\n"
                "Export with: yolo export model=yolo11n.pt format=onnx imgsz=640\n"
                "Then move yolo11n.onnx → od_service/models/yolo11n.onnx"
            )

        providers = self._select_providers()
        self._session = ort.InferenceSession(
            str(model_path), providers=providers
        )
        self._input_name: str = self._session.get_inputs()[0].name
        self._input_size: int = cfg.input_size
        self._conf_threshold: float = cfg.confidence_threshold
        self._last_inference_ms: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, image: np.ndarray) -> List[Detection]:
        """
        Run YOLO11n on a BGR image.
        Returns raw detections (no confidence filtering — done in postprocess.py).
        """
        blob, scale, (pad_w, pad_h) = self._preprocess(image)

        t0 = time.perf_counter()
        outputs = self._session.run(None, {self._input_name: blob})
        self._last_inference_ms = (time.perf_counter() - t0) * 1000.0

        return self._decode_output(
            outputs[0], orig_shape=image.shape,
            scale=scale, pad_w=pad_w, pad_h=pad_h,
        )

    def warmup(self) -> None:
        """Dummy inference to initialise ONNX runtime session."""
        dummy = np.zeros(
            (self._input_size, self._input_size, 3), dtype=np.uint8
        )
        self.detect(dummy)

    @property
    def last_inference_ms(self) -> float:
        """Latency of the most recent inference call (milliseconds)."""
        return self._last_inference_ms

    # ------------------------------------------------------------------
    # Pre-processing: BGR image → NCHW float32 blob + letterbox params
    # ------------------------------------------------------------------

    def _preprocess(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, float, tuple[int, int]]:
        h, w = image.shape[:2]
        size = self._input_size

        # Scale to fit within (size × size) while preserving aspect ratio
        scale = min(size / h, size / w)
        new_h = int(round(h * scale))
        new_w = int(round(w * scale))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Symmetric letterbox padding (grey fill)
        pad_h = (size - new_h) // 2
        pad_w = (size - new_w) // 2
        padded = cv2.copyMakeBorder(
            resized,
            pad_h, size - new_h - pad_h,
            pad_w, size - new_w - pad_w,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )

        # BGR → RGB, HWC → CHW, uint8 → float32 in [0, 1]
        blob = padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.ascontiguousarray(blob[np.newaxis])  # [1, 3, H, W]
        return blob, scale, (pad_w, pad_h)

    # ------------------------------------------------------------------
    # Post-processing: decode raw tensor → Detection objects
    # ------------------------------------------------------------------

    def _decode_output(
        self,
        raw: np.ndarray,          # shape [1, 4+num_classes, num_anchors]
        orig_shape: tuple,
        scale: float,
        pad_w: int,
        pad_h: int,
    ) -> List[Detection]:
        preds = raw[0].T          # [num_anchors, 4+num_classes]
        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]

        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_ids)), class_ids]

        # Early confidence filter (full filter applied in postprocess.py)
        mask = confidences >= self._conf_threshold
        boxes_xywh = boxes_xywh[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        orig_h, orig_w = orig_shape[:2]
        detections: List[Detection] = []

        for i in range(len(confidences)):
            cx, cy, bw, bh = boxes_xywh[i]

            # Remove letterbox padding and scale back to original image space
            x1 = int(np.clip((cx - bw / 2 - pad_w) / scale, 0, orig_w - 1))
            y1 = int(np.clip((cy - bh / 2 - pad_h) / scale, 0, orig_h - 1))
            x2 = int(np.clip((cx + bw / 2 - pad_w) / scale, 0, orig_w - 1))
            y2 = int(np.clip((cy + bh / 2 - pad_h) / scale, 0, orig_h - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            cid = int(class_ids[i])
            if cid >= len(COCO_CLASSES):
                continue

            detections.append(Detection(
                class_id=cid,
                class_name=COCO_CLASSES[cid],
                confidence=float(confidences[i]),
                bbox=(x1, y1, x2, y2),
            ))

        return detections

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _select_providers() -> list[str]:
        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

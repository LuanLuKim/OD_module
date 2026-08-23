"""JPEG decode and frame validation helpers."""
from __future__ import annotations

import numpy as np
import cv2

from .frame import Frame


def decode_jpeg(frame: Frame) -> np.ndarray:
    """
    Decode JPEG bytes to a BGR numpy array of shape (H, W, 3).
    Raises ValueError on decode failure.
    """
    buf = np.frombuffer(frame.jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(
            f"cv2.imdecode returned None for frame_id={frame.frame_id}. "
            "Payload may be corrupt or not a valid JPEG."
        )
    return img


def validate_frame(frame: Frame) -> None:
    """
    Raise ValueError if the frame is structurally invalid.
    Called before decode to catch obviously bad payloads early.
    """
    if not frame.jpeg_bytes:
        raise ValueError(f"frame_id={frame.frame_id}: empty JPEG payload")
    if len(frame.jpeg_bytes) < 64:
        raise ValueError(
            f"frame_id={frame.frame_id}: payload too small ({frame.size_bytes} bytes) to be a valid JPEG"
        )
    # JPEG magic bytes: FF D8
    if frame.jpeg_bytes[:2] != b"\xff\xd8":
        raise ValueError(
            f"frame_id={frame.frame_id}: payload does not start with JPEG magic bytes"
        )

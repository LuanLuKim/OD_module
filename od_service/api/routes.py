"""FastAPI route definitions for the OD service."""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from ..api.dependencies import get_od_service
from ..api.schemas import (
    FrameSubmitResponse,
    StateResponse,
    StatusResponse,
    WarningStateSchema,
)
from ..core.service import ODService
from ..transport.frame import Frame

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/od", tags=["OD"])


@router.post("/frame", response_model=FrameSubmitResponse, status_code=202)
async def submit_frame(
    frame_id: int = Form(..., description="Monotonic frame ID from ESP32-S3"),
    timestamp: float = Form(..., description="ESP32 capture time (Unix epoch)"),
    image: UploadFile = File(..., description="Raw JPEG payload"),
    service: Optional[ODService] = Depends(get_od_service),
):
    """
    Receive a JPEG frame from the Main Application.

    Non-blocking: the frame is placed in the latest-frame slot and the
    last *processed* WarningState is returned immediately (HTTP 202).
    YOLO inference runs asynchronously in the worker thread.
    """
    if service is None:
        raise HTTPException(status_code=503, detail="OD service not initialised")

    jpeg_bytes = await image.read()
    frame = Frame(frame_id=frame_id, timestamp=timestamp, jpeg_bytes=jpeg_bytes)
    state = service.submit_frame(frame)

    warning: Optional[WarningStateSchema] = None
    if state.is_initialised():
        warning = WarningStateSchema(
            frame_id=state.frame_id,
            timestamp=state.timestamp,
            level=state.level,
            direction=state.direction,
            class_name=state.class_name,
            approaching=state.approaching,
            risk_score=state.risk_score,
            time_to_high=state.time_to_high,
        )

    return FrameSubmitResponse(received=True, last_warning=warning)


@router.get("/state", response_model=StateResponse)
def get_state(
    service: Optional[ODService] = Depends(get_od_service),
):
    """Return the latest processed WarningState."""
    if service is None:
        raise HTTPException(status_code=503, detail="OD service not initialised")
    s = service.get_state()
    return StateResponse(
        level=s.level,
        direction=s.direction,
        class_name=s.class_name,
        approaching=s.approaching,
        risk_score=s.risk_score,
        time_to_high=s.time_to_high,
        updated_at=s.updated_at,
    )


@router.get("/status", response_model=StatusResponse)
def get_status(
    service: Optional[ODService] = Depends(get_od_service),
):
    """Health check."""
    if service is None:
        return StatusResponse(
            status="initialising", model_loaded=False,
            worker_alive=False, uptime_seconds=0.0,
        )
    return StatusResponse(
        status="running",
        model_loaded=True,
        worker_alive=service.is_alive(),
        uptime_seconds=round(service.uptime(), 1),
    )


@router.get("/metrics")
def get_metrics(
    service: Optional[ODService] = Depends(get_od_service),
):
    """Monitoring metrics snapshot."""
    if service is None:
        raise HTTPException(status_code=503, detail="OD service not initialised")
    return service.get_metrics()

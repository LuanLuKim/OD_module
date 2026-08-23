"""Pydantic request/response schemas for the OD API."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel


class WarningStateSchema(BaseModel):
    type: str = "OBSTACLE_WARNING"
    frame_id: int
    timestamp: float
    level: Literal["SAFE", "LOW", "HIGH"]
    direction: Literal["LEFT", "CENTER", "RIGHT"]
    class_name: Optional[str] = None
    approaching: bool
    risk_score: float
    time_to_high: Optional[float] = None

    model_config = {"populate_by_name": True}


class FrameSubmitResponse(BaseModel):
    received: bool = True
    last_warning: Optional[WarningStateSchema] = None


class StatusResponse(BaseModel):
    status: str
    model_loaded: bool
    worker_alive: bool
    uptime_seconds: float


class StateResponse(BaseModel):
    level: Literal["SAFE", "LOW", "HIGH"]
    direction: Literal["LEFT", "CENTER", "RIGHT"]
    class_name: Optional[str] = None
    approaching: bool
    risk_score: float
    time_to_high: Optional[float] = None
    updated_at: float

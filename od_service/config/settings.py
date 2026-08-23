"""Settings loader — reads configs/od.yaml into typed dataclasses."""
from __future__ import annotations

import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class ServerSettings:
    host: str = "0.0.0.0"
    port: int = 8002


@dataclass
class ModelSettings:
    path: str = "od_service/models/yolo11n.onnx"
    input_size: int = 640
    confidence_threshold: float = 0.25
    nms_iou_threshold: float = 0.45


@dataclass
class CameraSettings:
    fov_deg: float = 120.0             # Horizontal Field of View (e.g. 120 degrees)
    mount_offset_cm: float = 7.0       # Horizontal offset from head center (+7.0cm = right temple)
    mount_yaw_deg: float = 0.0         # Mechanical inward tilt (toe-in) in degrees


@dataclass
class FrameFilterSettings:
    enabled: bool = True
    thumbnail_size: Tuple[int, int] = (64, 48)
    safe_mad_threshold: float = 8.0
    low_mad_threshold: float = 4.0
    high_mad_threshold: float = 0.0


@dataclass
class CorridorSettings:
    # Trapezoid corridor parameters (compensates for camera mount on the right)
    left_ratio_top: float = 0.25       # Far-field left boundary (top of frame)
    right_ratio_top: float = 0.75      # Far-field right boundary (top of frame)
    left_ratio_bottom: float = 0.12    # Near-field left boundary (bottom of frame, shifted left)
    right_ratio_bottom: float = 0.72   # Near-field right boundary (bottom of frame)
    min_overlap: float = 0.10


@dataclass
class ProximitySettings:
    area_weight: float = 0.60
    bottom_weight: float = 0.40


@dataclass
class ApproachSettings:
    history_frames: int = 6
    min_delta: float = 0.005


@dataclass
class RiskSettings:
    corridor_weight: float = 0.35
    proximity_weight: float = 0.40
    approach_weight: float = 0.25
    high_override_corridor: float = 0.70
    high_override_proximity: float = 0.65
    approach_upgrade_threshold: float = 0.80


@dataclass
class WarningSettings:
    low_threshold: float = 0.40
    high_enter_threshold: float = 0.70
    high_exit_threshold: float = 0.55
    cooldown_ms: int = 2500


@dataclass
class TrackingSettings:
    iou_threshold: float = 0.30
    max_center_distance: float = 0.20
    max_age_frames: int = 10


@dataclass
class Settings:
    server: ServerSettings = field(default_factory=ServerSettings)
    camera: CameraSettings = field(default_factory=CameraSettings)
    model: ModelSettings = field(default_factory=ModelSettings)
    frame_filter: FrameFilterSettings = field(default_factory=FrameFilterSettings)
    corridor: CorridorSettings = field(default_factory=CorridorSettings)
    proximity: ProximitySettings = field(default_factory=ProximitySettings)
    approach: ApproachSettings = field(default_factory=ApproachSettings)
    risk: RiskSettings = field(default_factory=RiskSettings)
    warning: WarningSettings = field(default_factory=WarningSettings)
    tracking: TrackingSettings = field(default_factory=TrackingSettings)
    obstacle_classes: List[str] = field(default_factory=list)


_settings: Settings | None = None


def load_settings(path: str | Path = "configs/od.yaml") -> Settings:
    """Load od.yaml and return a fully populated Settings object."""
    global _settings
    p = Path(path)
    if not p.is_absolute():
        # Look relative to cwd or project root
        root = Path(__file__).resolve().parent.parent.parent
        candidate = root / p
        if candidate.exists():
            p = candidate

    with open(p, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    s = Settings()

    if "server" in raw:
        s.server = ServerSettings(**raw["server"])
    if "camera" in raw:
        s.camera = CameraSettings(**raw["camera"])
    if "model" in raw:
        s.model = ModelSettings(**raw["model"])
    if "frame_filter" in raw:
        ff = dict(raw["frame_filter"])
        if "thumbnail_size" in ff:
            ff["thumbnail_size"] = tuple(ff["thumbnail_size"])
        s.frame_filter = FrameFilterSettings(**ff)
    if "corridor" in raw:
        s.corridor = CorridorSettings(**raw["corridor"])
    if "proximity" in raw:
        s.proximity = ProximitySettings(**raw["proximity"])
    if "approach" in raw:
        s.approach = ApproachSettings(**raw["approach"])
    if "risk" in raw:
        s.risk = RiskSettings(**raw["risk"])
    if "warning" in raw:
        s.warning = WarningSettings(**raw["warning"])
    if "tracking" in raw:
        s.tracking = TrackingSettings(**raw["tracking"])
    if "obstacle_classes" in raw:
        s.obstacle_classes = raw["obstacle_classes"]

    _settings = s
    return s


def get_settings() -> Settings:
    """Return cached settings, loading from default path if needed."""
    global _settings
    if _settings is None:
        _settings = load_settings()
    return _settings

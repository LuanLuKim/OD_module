# Obstacle Detection (OD) Service — Developer Guide & Documentation

## 1. Overview & System Context

The **Obstacle Detection (OD) Module** is an independent, real-time microservice running on the Host Server (Port `8002`). It receives visual frames from the Smart Glasses (ESP32-S3) forwarded by the Main Application / Voice Server, identifies potential obstacles in the user's path, evaluates risk levels, and returns structured warning information for audio feedback (TTS).

```
ESP32-S3 (Glasses)
    │
    │  HTTP POST /process (Multipart: JPEG image + WAV audio)
    ▼
Main Application / Voice Server (:8000)
    ├── WAV  ──► STT → Intent Detection → TTS response
    └── JPEG ──► POST http://127.0.0.1:8002/od/frame (Fire & Forget / Loopback HTTP)
                     │
                     ▼
          OD Service (:8002)
          ┌───────────────────────────────────────────────────────────┐
          │ 1. Latest-Frame Slot (Drop stale frames, size=1)          │
          │ 2. FrameFilter (MAD scene-change check, skips static)     │
          │ 3. YOLO11n ONNX Detector (Low conf threshold, recall-first)│
          │ 4. MultiObjectTracker (IoU + Center distance matching)    │
          │ 5. Corridor & Proximity Engines (Spatial analysis)        │
          │ 6. Approach Engine (Temporal linear regression slope)     │
          │ 7. Risk Scorer + Rule Overrides (SAFE / LOW / HIGH)       │
          │ 8. Warning State Machine (Hysteresis & Cooldown debounce) │
          └───────────────────────────────────────────────────────────┘
```

---

## 2. Core Design Principles

1. **Recall Over Precision**: A false alarm (e.g. warning about a trash can slightly off-center) is acceptable, but a missed obstacle (walking into a pillar or person) is dangerous.
2. **Freshness Over Completeness**: Process the newest available frame. If frames arrive faster than inference speed, intermediate frames are dropped immediately rather than queueing up.
3. **Decoupled Architecture**: OD only analyzes vision and outputs structured JSON events. It does not handle audio, microphones, or network hardware directly.
4. **Moving & Stationary Detection**: Moving obstacles are detected via bounding box expansion rates, while stationary obstacles (walls, doors, benches) are identified through proximity and corridor intersection.

---

## 3. Detailed Component & Class Breakdown

### 📦 `od_service/transport/` — Frame Ingestion & Pre-Filtering

#### `frame.py`
- **`Frame` (Dataclass)**:
  - Represents a single image frame received from the ESP32.
  - `frame_id: int`: Monotonically increasing ID from the camera board.
  - `timestamp: float`: Capture time (Unix epoch) used to measure end-to-end latency.
  - `jpeg_bytes: bytes`: The raw compressed JPEG image.
  - `received_at: float`: Host arrival timestamp.
  - `network_latency_ms`: Property calculating `(received_at - timestamp) * 1000`.

#### `protocol.py`
- **`validate_frame(frame: Frame)`**:
  - Checks that the frame payload is non-empty, larger than 64 bytes, and starts with valid JPEG magic bytes (`\xFF\xD8`).
- **`decode_jpeg(frame: Frame) -> np.ndarray`**:
  - Uses OpenCV (`cv2.imdecode`) to decompress JPEG bytes into a standard BGR numpy array `(Height, Width, 3)`.

#### `frame_filter.py`
- **`FrameFilter` (Class)**:
  - Reduces Host CPU workload by checking if the scene has changed before running heavy YOLO inference.
  - **`should_process(bgr, level) -> bool`**:
    - Downsamples the frame to a small 64×48 grayscale thumbnail (~0.3 ms).
    - Computes **Mean Absolute Difference (MAD)** against the last processed frame.
    - **Adaptive Thresholds**:
      - `SAFE`: High threshold (skips aggressively when nothing is happening).
      - `LOW`: Moderate threshold.
      - `HIGH`: Threshold is `0.0` (never skips any frame during critical situations).
  - **`mark_processed(bgr)`**: Updates the reference thumbnail after a frame is processed by YOLO.
  - **`reset()`**: Clears reference thumbnail upon starting a new session.

---

### 📦 `od_service/vision/` — Object Detection

#### `detector.py`
- **`Detection` (Dataclass)**:
  - Holds a single detected object: `class_id`, `class_name`, `confidence`, and bounding box `bbox = (x1, y1, x2, y2)`.
  - Properties: `width`, `height`, `area`, `center` `(cx, cy)`.
- **`Detector` (Abstract Base Class)**:
  - Defines the standard interface: `detect(image)` and `warmup()`.

#### `postprocess.py`
- **`filter_detections(detections, confidence_threshold, allowed_classes)`**:
  - Discards detections below threshold or not in the obstacle allowlist.
- **`nms(detections, iou_threshold=0.45)`**:
  - Class-aware Non-Maximum Suppression. Eliminates duplicate overlapping boxes for the same object without suppressing different overlapping classes (e.g. a person carrying a backpack).
- **`_iou(bbox_a, bbox_b)`**:
  - Computes Intersection-over-Union between two rectangular boxes.

#### `model.py`
- **`YOLO11nDetector(Detector)` (Class)**:
  - Uses **ONNX Runtime** to execute the YOLO11n neural network.
  - Automatically selects `CUDAExecutionProvider` if an NVIDIA GPU is present, otherwise defaults to `CPUExecutionProvider`.
  - **`_preprocess(image)`**: Resizes with letterboxing (grey borders) to keep the original aspect ratio at 640×640.
  - **`_decode_output(...)`**: Parses the output tensor `[1, 84, 8400]`, extracts class confidences, and maps bounding box coordinates back to the original image dimensions.
  - **`detect(image) -> List[Detection]`**: Performs inference and returns raw detections.
  - **`warmup()`**: Runs a dummy image during startup so the first user frame does not suffer initialization lag.

---

### 📦 `od_service/tracking/` — Multi-Object Tracking

#### `matching.py`
- **`centre_distance(box_a, box_b, diag)`**:
  - Calculates normalized distance between two box centers relative to frame diagonal.
- **`match_detections(tracks, detections, frame_w, frame_h, ...)`**:
  - Associates current detections with existing tracks using a composite cost of IoU and center distance.

#### `tracker.py`
- **`ObjectTrack` (Dataclass)**:
  - Represents an object tracked across multiple frames.
  - Stores `track_id`, `class_name`, `bbox`, `frames_seen`, `frames_missed`.
  - `bbox_history` & `area_history`: Deques storing recent positions and normalized bounding-box areas for temporal analysis.
  - `is_confirmed`: Requires an object to appear in at least 2 frames before generating warnings (filters transient camera noise).
- **`MultiObjectTracker` (Class)**:
  - **`update(detections, frame_w, frame_h)`**: Updates existing tracks, initializes new ones, ages out lost objects, and returns all confirmed active tracks.

---

### 📦 `od_service/risk/` — Spatial, Proximity & Approach Analysis

#### `corridor.py`
- **`CorridorEngine` (Class)**:
  - Models the user's forward walking path (default: center 20% to 80% of the frame width).
  - **`overlap(track, frame_w, frame_h) -> float`**: Computes what percentage of the object's bounding box is inside the walking corridor (`0.0` = completely clear, `1.0` = dead center).

#### `proximity.py`
- **`ProximityEngine` (Class)**:
  - Estimates distance without expensive LiDAR or depth cameras using two visual heuristics:
    1. **Area Ratio**: Bounding box size relative to screen size (using square-root scaling for perceptual balance).
    2. **Bottom Position**: How low the bottom edge of the box is in the frame (objects on the ground closer to user appear lower in the camera view).
  - **`score(track, frame_w, frame_h) -> float`**: Returns a proximity score between `0.0` (far away) and `1.0` (right in front).

#### `approach.py`
- **`ApproachEngine` (Class)**:
  - Analyzes the rate of change in bounding box area over time.
  - **`score(track) -> (approach_score, approaching: bool)`**:
    - Calculates the linear regression slope of `area_history`.
    - Positive slope > threshold indicates the obstacle is getting closer (either moving toward user or user walking toward it).

#### `scorer.py`
- **`RiskScorer` (Class)**:
  - Combines weighted components:
    $$\text{Risk} = (w_1 \cdot \text{Corridor}) + (w_2 \cdot \text{Proximity}) + (w_3 \cdot \text{Approach})$$
  - **Rule Overrides (Safety-First)**:
    - *Override 1*: Large object directly in the corridor $\rightarrow$ immediately forces **HIGH** level.
    - *Override 2*: Very rapid approach speed $\rightarrow$ immediately upgrades risk level.
  - **`_direction(bbox, frame_w)`**: Classifies position into `LEFT`, `CENTER`, or `RIGHT`.

#### `predictor.py`
- **`PredictiveLayer` (Class)**:
  - Reserved for Phase 6: Extrapolates proximity trend to estimate `time_to_high` (seconds until an approaching object reaches critical danger distance).

---

### 📦 `od_service/warning/` — State Machine & Debounce

#### `state_machine.py`
- **`WarningStateMachine` (Class)**:
  - Manages transitions between `SAFE`, `LOW`, and `HIGH`.
  - Implements **Hysteresis**:
    - Entering `HIGH` requires score $> 0.70$.
    - Leaving `HIGH` requires score $< 0.55$.
    - Prevents rapid oscillation (flickering warnings) when risk hovers near boundary thresholds.

#### `debounce.py`
- **`CooldownManager` (Class)**:
  - Prevents flooding audio TTS with repeated alerts.
  - Increases in danger (e.g. `SAFE` $\rightarrow$ `LOW` $\rightarrow$ `HIGH`) are dispatched **immediately**.
  - Decreases or repeated warnings at the same level are suppressed until the cooldown timer (e.g. 2.5s) expires.

---

### 📦 `od_service/core/` — Pipeline & Microservice Orchestration

#### `state.py`
- **`WarningState` (Dataclass)**:
  - Holds the latest global warning snapshot (`level`, `direction`, `class_name`, `approaching`, `risk_score`, `time_to_high`, `frame_id`, `timestamp`).
  - **`to_warning_dict()`**: Formats into the canonical JSON dictionary.

#### `pipeline.py`
- **`ODPipeline` (Class)**:
  - Stateful engine running exclusively on the worker thread.
  - Orchestrates the full sequence:
    `Validate Frame` $\rightarrow$ `Decode JPEG` $\rightarrow$ `FrameFilter` $\rightarrow$ `YOLO Detect` $\rightarrow$ `NMS` $\rightarrow$ `Tracker` $\rightarrow$ `Risk Analysis` $\rightarrow$ `State Transition` $\rightarrow$ `WarningState`.

#### `service.py`
- **`ODService` (Class)**:
  - Owns the background daemon worker thread and the size-1 `latest_frame` buffer.
  - **`submit_frame(frame) -> WarningState`**:
    - Non-blocking. Replaces the waiting slot with the latest frame and returns the most recent processed `WarningState` immediately (HTTP 202).
  - **`get_state() -> WarningState`**: Thread-safe copy of the active warning.
  - **`get_metrics() -> dict`**: Returns real-time latency and FPS statistics.

---

### 📦 `od_service/monitoring/` — Metrics Collector

#### `metrics.py`
- **`Metrics` (Class)**:
  - Thread-safe tracking of:
    - Received FPS & Processed FPS (5-second rolling window).
    - Dropped frame count & Filtered frame count.
    - Inference latency percentiles (P50, P95, P99).
    - Service uptime.

---

### 📦 `od_service/api/` — FastAPI Endpoints

#### `routes.py`
- **`POST /od/frame`**:
  - Accepts `multipart/form-data` with `frame_id`, `timestamp`, and `image` file.
  - Returns `202 Accepted` with `last_warning` JSON.
- **`GET /od/state`**:
  - Returns current warning state (`SAFE`, `LOW`, or `HIGH`).
- **`GET /od/status`**:
  - Healthcheck returning service state, model status, and uptime.
- **`GET /od/metrics`**:
  - Returns performance and latency metrics for benchmarking.

---

## 4. Warning JSON Schema Reference

When the Main Application queries `/od/state` or receives the response from `POST /od/frame`, it gets:

```json
{
  "type": "OBSTACLE_WARNING",
  "frame_id": 152,
  "timestamp": 1724231234.123,
  "level": "HIGH",
  "direction": "CENTER",
  "class": "person",
  "approaching": true,
  "risk_score": 0.84,
  "time_to_high": null
}
```

### Field Definitions for Voice/TTS Integration:

| Field | Type | Values | How Voice/TTS Uses It |
|---|---|---|---|
| `level` | `str` | `"SAFE"`, `"LOW"`, `"HIGH"` | Controls urgency. `SAFE` = no sound. `LOW` = subtle tone or cue. `HIGH` = immediate voice alert. |
| `direction` | `str` | `"LEFT"`, `"CENTER"`, `"RIGHT"` | Spatial announcement (e.g. *"Obstacle on your left"* vs *"Ahead"*). |
| `class` | `str` / `null` | `"person"`, `"chair"`, `"car"`, etc. | Allows specific alerts (e.g. *"Person approaching"* instead of generic sound). |
| `approaching`| `bool` | `true`, `false` | Distinguishes static objects from closing threats. |
| `risk_score` | `float`| `0.00` to `1.00` | Optional fine-grained urgency metric. |
| `time_to_high`| `float`/`null`| Seconds (e.g. `1.2`) | Estimated time until collision (Phase 6 predictive feature). |

---

## 5. Configuration Settings Reference (`configs/od.yaml`)

| Section | Parameter | Default | Meaning |
|---|---|---|---|
| `server` | `port` | `8002` | OD microservice listen port. |
| `model` | `confidence_threshold` | `0.25` | Lower threshold prioritizes recall over precision. |
| `model` | `nms_iou_threshold` | `0.45` | IoU threshold to deduplicate detections. |
| `frame_filter` | `safe_mad_threshold` | `8.0` | MAD threshold to skip static frames in SAFE state. |
| `corridor` | `left_ratio` / `right_ratio` | `0.20` / `0.80` | Horizontal bounds (20%-80%) of walking corridor. |
| `proximity` | `area_weight` / `bottom_weight` | `0.60` / `0.40` | Relative weights for size vs vertical screen position. |
| `risk` | `high_override_corridor` | `0.70` | Direct safety rule: if corridor overlap > 70% and proximity > 65% $\rightarrow$ force HIGH. |
| `warning` | `high_enter_threshold` | `0.70` | Risk score needed to trigger HIGH warning. |
| `warning` | `high_exit_threshold` | `0.55` | Hysteresis: risk must fall below 0.55 to exit HIGH. |
| `warning` | `cooldown_ms` | `2500` | Minimum interval (ms) between repeated audio alerts. |

---

## 6. How to Run & Test

### Setup Environment
```bash
conda create -n visioncare-od python=3.11 -y
conda activate visioncare-od
pip install -r requirements.txt
pip install ultralytics
```

### Export YOLO11n Model
```bash
python scripts/export_yolo.py --model yolo11n.pt --imgsz 640
```

### Run Unit & Integration Tests
```bash
pytest od_service/tests/ -v
```

### Start OD Microservice
```bash
python -m od_service.main
```

### Run Simulation Client
```bash
python scripts/simulate_client.py --fps 5 --duration 10
```

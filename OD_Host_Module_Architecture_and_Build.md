# Host Obstacle Detection (OD) Module

## 1. Mục tiêu

Module **Obstacle Detection (OD)** là một service chạy độc lập trên Host Server, chịu trách nhiệm tiếp nhận ảnh từ ESP32-S3, phát hiện vật thể, đánh giá mức độ nguy hiểm và trả về trạng thái cảnh báo cho hệ thống chính.

OD không xử lý camera trực tiếp và không chạy trên ESP32-S3.

```text
ESP32-S3
    │ image/frame
    ▼
┌──────────────────────────────┐
│        OD Service            │
│          HOST                │
│                              │
│ Receive → Detect → Analyze   │
│          → Predict → Warn    │
└──────────────┬───────────────┘
               │ Warning Event
               ▼
        Main Application
               │
               ▼
              TTS
```

Mục tiêu:

- Chạy độc lập với STT → Intent → TTS.
- Có API rõ ràng để hệ thống chính kết nối.
- Tối ưu cho streaming frame liên tục.
- Ưu tiên Recall hơn Precision.
- Không để frame cũ tích tụ trong queue.
- Đánh giá `SAFE / LOW / HIGH`.
- Theo dõi xu hướng vật thể tiến lại gần.
- Có thể mở rộng sang predictive warning.
- Có thể thay model/threshold mà không ảnh hưởng hệ thống chính.

---

## 2. Kiến trúc tổng thể

```text
                    GLASSES
                       │
                       │ Camera
                       ▼
                  ESP32-S3
                       │
                       │ Wi-Fi
                       ▼
                 ┌─────────────┐
                 │   OD API    │
                 │   /stream   │
                 └──────┬──────┘
                        │
                        ▼
                    OD ENGINE
                        │
        ┌───────────────┼───────────────┐
        │               │               │
      YOLO          Risk Engine      Tracker
        │               │               │
        └───────────────┼───────────────┘
                        │
                        ▼
                  Warning Event
                        │
                        ▼
                 Main Application
                        │
              ┌─────────┴─────────┐
              ▼                   ▼
            Intent               TTS
```

OD là một **bounded subsystem**: nhận frame và trả về detection/risk/warning information.

Hệ thống chính không cần biết YOLO model, tracker, corridor hay công thức proximity hoạt động thế nào.

---

# 3. Layer Architecture

Không nên để API chứa trực tiếp logic YOLO.

```text
API Layer
    ↓
OD Service / Pipeline
    ↓
Detection Engine
    ↓
Tracking
    ↓
Risk Engine
    ↓
Warning State Machine
    ↓
Event Dispatcher
```

Đề xuất cấu trúc:

```text
od_service/
├── api/
│   ├── routes.py
│   ├── schemas.py
│   └── session.py
│
├── core/
│   ├── service.py
│   ├── pipeline.py
│   └── state.py
│
├── vision/
│   ├── detector.py
│   ├── postprocess.py
│   └── model.py
│
├── tracking/
│   ├── tracker.py
│   └── matching.py
│
├── risk/
│   ├── corridor.py
│   ├── proximity.py
│   ├── approach.py
│   ├── predictor.py
│   └── scorer.py
│
├── warning/
│   ├── state_machine.py
│   └── debounce.py
│
├── transport/
│   ├── frame.py
│   └── protocol.py
│
├── monitoring/
│   └── metrics.py
│
├── config/
│   └── settings.py
│
├── models/
│   └── yolo_obstacle.onnx
│
├── tests/
└── main.py
```

---

# 4. API Layer

API nên phục vụ hai nhóm chức năng.

## Control API

Ví dụ:

```text
POST /od/session/start
POST /od/session/stop
GET  /od/status
GET  /od/config
GET  /od/state
```

Dùng cho:

- start/stop OD session;
- health check;
- lấy trạng thái;
- configuration.

## Vision Stream

Frame nên đi qua một **persistent connection**, ví dụ:

```text
WS /od/stream/{session_id}
```

Không nên tạo một HTTP connection mới cho từng frame vì connection overhead có thể ảnh hưởng latency.

Protocol cụ thể có thể chọn sau giữa WebSocket, UDP, QUIC hoặc một TCP-based protocol.

---

# 5. Session Model

Mỗi glasses nên có một OD session:

```text
Session
├── session_id
├── device_id
├── latest_frame
├── tracker_state
├── risk_state
├── warning_state
└── metrics
```

Start:

```json
{
  "device_id": "glasses_01"
}
```

Response:

```json
{
  "session_id": "abc123",
  "status": "running"
}
```

Session giúp tách state của từng thiết bị và tạo khả năng mở rộng sau này.

---

# 6. Frame Protocol

Mỗi frame nên có:

```json
{
  "frame_id": 152,
  "timestamp": 1724231234.123,
  "image": "<JPEG binary>"
}
```

Trong implementation thực tế, image nên truyền dưới dạng binary thay vì Base64 nếu protocol cho phép.

`frame_id` dùng để:

- debug;
- phát hiện frame bị mất;
- đồng bộ kết quả.

`timestamp` dùng để đo:

```text
capture → warning
```

thay vì chỉ đo request → response.

---

# 7. Latest-Frame Architecture

Đây là thành phần quan trọng nhất của pipeline.

Không nên:

```text
Network
  ↓
Queue
  ↓
F1
F2
F3
F4
F5
...
```

vì khi inference/network chậm, frame sẽ trở nên cũ.

Nên dùng:

```text
Incoming Frames
      │
      ▼
┌───────────────────┐
│ Latest Frame Slot │
│      size = 1     │
└─────────┬─────────┘
          │
          ▼
      OD Worker
```

Nếu detector đang xử lý F100, trong lúc đó F101–F104 đến thì chỉ giữ F104.

Khi F100 hoàn thành:

```text
F100 → F104
```

Không cần xử lý F101 → F102 → F103.

Nguyên tắc:

> **Freshness quan trọng hơn completeness.**

---

# 8. Frame Processing Pipeline

Một frame đi qua:

```text
Frame Received
      ↓
Validation
      ↓
Decode JPEG
      ↓
YOLO
      ↓
Post-processing
      ↓
Tracking
      ↓
Corridor Analysis
      ↓
Proximity Analysis
      ↓
Approach Analysis
      ↓
Risk Estimation
      ↓
Prediction
      ↓
Warning State Machine
      ↓
Warning Event
```

Các bước sau YOLO phải nhẹ để không tạo latency không cần thiết.

---

# 9. Detection Engine

Detection Engine chịu trách nhiệm duy nhất:

```text
image
  ↓
YOLO
  ↓
detections
```

Internal representation có thể là:

```python
Detection(
    class_id=0,
    class_name="person",
    confidence=0.42,
    bbox=(x1, y1, x2, y2)
)
```

Nên giữ detector độc lập với API và Risk Engine.

## Model abstraction

```text
Detector
   │
   └── YOLODetector
```

Sau này có thể thay:

```text
YOLOv8n
→ YOLO11n
→ model khác
```

mà không cần sửa Risk Engine.

---

# 10. Model Lifecycle

Model phải được load một lần khi service khởi động:

```text
OD startup
    ↓
Load ONNX model
    ↓
Create inference session
    ↓
READY
    ↓
Frame → inference
Frame → inference
...
```

Không được load model cho từng frame.

---

# 11. Post-processing

```text
Raw detections
      ↓
Confidence filtering
      ↓
NMS / output processing
      ↓
Valid detections
```

Do hệ thống ưu tiên recall, confidence threshold ban đầu nên tương đối thấp và được calibration bằng dữ liệu thực tế.

Ví dụ có thể benchmark:

```text
0.20
0.25
0.30
0.40
```

Không nên mặc định đặt threshold cao chỉ để giảm false positive.

---

# 12. Tracking

Phiên bản đầu không cần tracker quá phức tạp.

Mục tiêu:

> Xác định detection ở frame hiện tại có phải cùng object với frame trước hay không.

Có thể bắt đầu bằng:

```text
class
+
bbox center distance
+
IoU
```

Mỗi track lưu:

```text
ObjectTrack
├── id
├── class
├── bbox_history
├── area_history
├── position_history
└── timestamps
```

Thông tin này được sử dụng cho temporal analysis.

---

# 13. Corridor Engine

Corridor mô phỏng vùng di chuyển phía trước người dùng:

```text
          Far
           │
       ┌───────┐
      /              /               /                /_______________        Camera
```

Với mỗi detection:

```text
bbox
  ↓
intersection with corridor
  ↓
overlap ratio
```

Output:

```text
corridor_overlap ∈ [0, 1]
```

Corridor nên tương đối rộng vì hệ thống ưu tiên recall.

---

# 14. Proximity Engine

Không cố đo khoảng cách tuyệt đối theo mét.

Tạo:

```text
proximity_score ∈ [0, 1]
```

dựa trên:

```text
bbox area ratio
+
bbox bottom position
```

Concept:

```text
bbox nhỏ
→ tương đối xa
→ proximity thấp

bbox lớn
→ tương đối gần
→ proximity cao
```

và:

```text
bottom bbox gần đáy frame
→ thường gần camera hơn
```

Threshold cần calibration bằng dữ liệu thực tế.

---

# 15. Approach Engine

Dùng lịch sử bbox để xác định object có tiến lại gần hay không.

Ví dụ:

```text
area:
0.03
0.04
0.06
0.09
```

Cho thấy:

```text
area ↑
    ↓
approaching
```

Có thể tạo:

```text
approach_score ∈ [0, 1]
```

Phiên bản đầu không cần machine learning cho tầng này.

---

# 16. Risk Engine

Risk Engine kết hợp:

```text
Proximity
    +
Path relevance
    +
Approach
    ↓
Risk
```

Một score concept:

```text
risk =
    w1 × proximity
  + w2 × corridor_overlap
  + w3 × approach
```

Có thể bổ sung detection confidence, nhưng confidence không nên có trọng số quá lớn vì mục tiêu là recall.

## Rule Override

Weighted score không nên là cơ chế duy nhất.

Ví dụ:

```text
IF corridor_overlap high
AND proximity high
→ HIGH
```

hoặc:

```text
IF approach very high
→ upgrade LOW → HIGH
```

Điều này giúp các tín hiệu nguy hiểm không bị weighted average làm giảm quá mức.

---

# 17. Predictive Layer

Sau khi có temporal history:

```text
proximity(t)
proximity(t-1)
proximity(t-2)
...
```

có thể ước lượng xu hướng.

Ví dụ:

```text
Current = LOW

proximity:
0.30
0.38
0.47
0.58
```

Nếu HIGH threshold = 0.70, hệ thống có thể ước lượng:

```text
time_to_high
```

Output:

```json
{
  "risk": "low",
  "approaching": true,
  "time_to_high": 0.8
}
```

Predictive layer có thể triển khai sau khi detection/tracking ổn định.

---

# 18. Warning State Machine

Risk Engine không gọi TTS trực tiếp.

Nó tạo:

```text
SAFE
LOW
HIGH
```

Sau đó Warning State Machine quyết định có phát event hay không.

```text
SAFE
  ↓
LOW
  ↓
HIGH
```

## Hysteresis

Ví dụ:

```text
LOW → HIGH:
score > 0.70

HIGH → LOW:
score < 0.55
```

Việc dùng hai threshold khác nhau tránh state oscillation.

---

# 19. Debounce / Cooldown

Không phát warning ở mọi frame:

```text
HIGH
HIGH
HIGH
HIGH
```

Chỉ trigger khi:

```text
SAFE → LOW
LOW → HIGH
```

hoặc warning level tăng.

Ví dụ:

```text
HIGH warning
      ↓
TTS event
      ↓
cooldown
      ↓
nếu vẫn HIGH → không phát lại
```

Nếu risk tăng từ LOW lên HIGH thì có thể trigger ngay.

---

# 20. Warning Event

OD không điều khiển TTS trực tiếp.

OD tạo event:

```json
{
  "type": "OBSTACLE_WARNING",
  "level": "HIGH",
  "direction": "CENTER",
  "class": "person",
  "approaching": true,
  "risk_score": 0.84
}
```

Hệ thống chính:

```text
OD
 ↓
Warning Event
 ↓
Main Application
 ↓
TTS
```

Như vậy OD không phụ thuộc vào implementation của audio subsystem.

---

# 21. API Integration với Main Application

Có thể chia API thành:

```text
Main Application
       │
       ├── Control
       │
       └── Warning Event
              ▲
              │
             OD
```

Control:

```text
POST /od/session/start
POST /od/session/stop
GET  /od/status
GET  /od/state
```

Warning nên theo hướng event-driven thay vì polling liên tục:

```text
OD
 ↓
WebSocket / event channel
 ↓
Main Application
```

Vì warning là event, không phải dữ liệu cần query liên tục.

---

# 22. API không được block inference

Không nên:

```text
Request frame
 ↓
Run YOLO
 ↓
Run risk
 ↓
Response
```

cho mọi frame.

Nên:

```text
                 OD SERVICE
                     │
          ┌──────────┴──────────┐
          │                     │
          ▼                     ▼
      API Server           OD Worker
                                │
                              YOLO
                                │
                              Risk
                                │
          └──────────┬──────────┘
                     ▼
                 Event Bus
```

API/stream receiver đưa frame vào latest-frame slot, còn worker xử lý độc lập.

---

# 23. Threading / Worker Model

Một kiến trúc ban đầu đơn giản:

```text
Network Receiver
       │
       ▼
Latest Frame Buffer
       │
       ▼
Inference Worker
       │
       ▼
Risk / Warning
       │
       ▼
Event Dispatcher
```

Có thể gộp inference + risk vào cùng worker vì Risk Engine rất nhẹ.

Không dùng queue vô hạn.

---

# 24. Host CPU Scheduling

Host đồng thời chạy:

```text
STT
Intent
TTS
OD
```

OD là background workload.

Nếu CPU contention xảy ra:

```text
OD FPS ↓
```

được ưu tiên hơn:

```text
STT latency ↑
TTS latency ↑
```

OD có thể bỏ frame cũ và xử lý frame mới, trong khi STT/TTS cần responsiveness.

---

# 25. Configuration

Threshold/model settings không nên hard-code.

Ví dụ:

```yaml
model:
  path: models/yolo_obstacle.onnx
  input_size: 640
  confidence_threshold: 0.25

sampling:
  normal: 5

risk:
  corridor_weight: 0.35
  proximity_weight: 0.40
  approach_weight: 0.25

warning:
  low_threshold: 0.40
  high_enter_threshold: 0.70
  high_exit_threshold: 0.55
  cooldown_ms: 2500
```

Các giá trị chỉ là placeholder để benchmark, không phải giá trị cuối cùng.

---

# 26. Monitoring

OD nên có metrics:

```text
FPS received
FPS processed
Frames dropped
Inference latency
P50 latency
P95 latency
P99 latency
Network latency
Active tracks
Current risk level
```

Đặc biệt:

```text
Frames received
Frames processed
Frames dropped
```

giúp xác định hệ thống có đang backlog hay không.

---

# 27. Latency Measurement

Mỗi frame nên có timestamp:

```text
t_capture
t_receive
t_decode
t_inference_start
t_inference_end
t_risk
t_warning
t_send
```

Đo:

```text
Network latency
Inference latency
Risk latency
End-to-end latency
```

Metric chính:

```text
capture → warning
```

chứ không chỉ:

```text
YOLO inference
```

---

# 28. Recall-oriented Evaluation

Không đánh giá OD chỉ bằng mAP/Precision.

Nên có:

```text
Obstacle Recall
Warning Recall
Miss Rate
False Alarm Rate
```

Quan trọng nhất:

```text
Miss Rate
```

vì mục tiêu là hạn chế bỏ sót.

Nên đánh giá từng tầng:

```text
Detection Recall
       ↓
Path Recall
       ↓
Risk Recall
       ↓
Warning Recall
```

Ví dụ YOLO detect được person nhưng Corridor Engine loại nhầm object khỏi path thì toàn pipeline vẫn tạo false negative.

---

# 29. Build theo từng phase

## Phase 1 — Detector

```text
Image
 ↓
YOLO
 ↓
Detection
```

Mục tiêu:

- model chạy ổn định;
- đo inference latency;
- xác định confidence threshold.

## Phase 2 — Streaming

```text
ESP32
 ↓
API
 ↓
Latest-frame buffer
 ↓
YOLO
```

Mục tiêu:

- truyền frame;
- đo network latency;
- kiểm tra dropped frames;
- kiểm tra freshness.

## Phase 3 — Spatial Analysis

Thêm:

```text
Corridor
Proximity
```

Mục tiêu:

```text
Detection
 ↓
Path relevance
 ↓
Relative proximity
```

## Phase 4 — Temporal Analysis

Thêm:

```text
Tracking
Approach
```

Mục tiêu:

```text
Current state + history
        ↓
Approaching?
```

## Phase 5 — Risk Engine

Thêm:

```text
SAFE
LOW
HIGH
```

và calibration threshold.

## Phase 6 — Predictive Warning

Thêm:

```text
time_to_danger
```

và early warning.

## Phase 7 — Integration

Kết nối:

```text
OD
 ↓
Main Application API/Event
 ↓
TTS
```

---

# 30. Repository Structure

```text
project/
│
├── main_app/
│   ├── stt/
│   ├── intent/
│   ├── tts/
│   └── ...
│
├── od_service/
│   ├── api/
│   ├── core/
│   ├── vision/
│   ├── tracking/
│   ├── risk/
│   ├── warning/
│   ├── transport/
│   ├── monitoring/
│   ├── config/
│   ├── models/
│   │   └── yolo_obstacle.onnx
│   ├── tests/
│   └── main.py
│
└── configs/
    └── od.yaml
```

OD có thể chạy như service riêng:

```text
Main Application
       │
       │ API / Event
       ▼
OD Service
       │
       ▼
YOLO
```

Ưu điểm:

- OD crash không nhất thiết làm main application crash.
- Có thể restart OD độc lập.
- Có thể monitor riêng.
- Dễ benchmark.
- Dễ thay model.
- Dễ scale.

---

# 31. End-to-end Flow

```text
OV2640
  ↓
ESP32-S3
  ↓
1/5 Frame Sampling
  ↓
JPEG
  ↓
Wi-Fi
  ↓
OD API / Stream
  ↓
Latest Frame
  ↓
YOLO
  ↓
Detection
  ↓
Tracking
  ↓
Corridor + Proximity
  ↓
Approach
  ↓
Risk
  ↓
Prediction
  ↓
SAFE / LOW / HIGH
  ↓
Warning State Machine
  ↓
Warning Event
  ↓
Main Application API
  ↓
TTS
```

---

# 32. Core Design Philosophy

### 1. Decouple

OD là service độc lập với STT/Intent/TTS.

### 2. Freshness over completeness

Không cần xử lý mọi frame. Luôn ưu tiên frame mới nhất.

### 3. Recall over precision

Threshold thấp hơn, corridor rộng hơn và warning sớm hơn để hạn chế false negative.

### 4. Current state + temporal prediction

Không chỉ nhìn object hiện tại mà còn xem object đang tiến lại gần như thế nào.

### 5. API-first integration

OD chỉ expose detection/risk/warning information. Hệ thống chính quyết định cách sử dụng event đó, đặc biệt là TTS.

---

## Kết luận

Module OD nên được xây dựng như một **independent real-time service trên Host**, nằm giữa ESP32-S3 và hệ thống chính.

```text
ESP32-S3
    ↓
Frame Stream
    ↓
OD API
    ↓
Latest Frame
    ↓
YOLO
    ↓
Tracking
    ↓
Corridor / Proximity
    ↓
Approach
    ↓
Risk
    ↓
Predictive Warning
    ↓
SAFE / LOW / HIGH
    ↓
Warning Event
    ↓
Main Application
    ↓
TTS
```

Điểm quan trọng nhất khi build là giữ **API Layer, Detection Engine và Risk Engine độc lập**. Nhờ vậy nhóm có thể thay YOLO, thay protocol, tune threshold hoặc thay phương pháp proximity mà không phải viết lại phần tích hợp với hệ thống chính.

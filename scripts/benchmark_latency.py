"""
Latency & Performance Benchmark Tool for OD Service.

Modes:
  1. Standalone Model Benchmark (--mode standalone):
     Measures pre-process, ONNX inference, post-process, and total FPS directly in-memory.
  2. Live End-to-End API Benchmark (--mode live):
     Sends continuous frames (synthetic, image file, or webcam) to http://127.0.0.1:8002/od/frame
     and measures HTTP round-trip latency, frame capture-to-warning latency, and server stats.
  3. Real-Time Webcam Stream (--mode webcam):
     Captures webcam smoothly, streams frames in background at target FPS (e.g. 5-10 FPS),
     and displays live video HUD with realtime latency, warning state, and detection results.

Usage:
    # 1. Benchmark standalone YOLO11n ONNX model on GPU/CPU (100 runs):
    python scripts/benchmark_latency.py --mode standalone --runs 100

    # 2. Benchmark live service at 5 FPS for 10 seconds:
    python scripts/benchmark_latency.py --mode live --fps 5 --duration 10

    # 3. Stream from live Webcam to OD Service and display real-time latency overlay:
    python scripts/benchmark_latency.py --mode webcam --camera 0 --fps 5
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import httpx

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from od_service.config.settings import load_settings
from od_service.vision.model import YOLO11nDetector
from od_service.vision.postprocess import filter_detections, nms


def benchmark_standalone(runs: int = 100, imgsz: int = 640):
    """Measures standalone detector latency breakdown in ms."""
    print("=" * 65)
    print("  STANDALONE YOLO11n ONNX INFERENCE BENCHMARK")
    print("=" * 65)

    settings = load_settings("configs/od.yaml")
    detector = YOLO11nDetector(settings.model)
    allowed_classes = set(settings.obstacle_classes)

    print(f"[*] Providers in use: {detector._session.get_providers()}")
    print("[*] Warming up model (10 iterations)...")
    dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(10):
        detector.detect(dummy)

    print(f"[*] Running {runs} timed iterations...")
    preprocess_times = []
    inference_times = []
    postprocess_times = []
    total_times = []

    for i in range(runs):
        # Generate random image to simulate camera input
        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        t0 = time.perf_counter()
        blob, scale, pads = detector._preprocess(img)
        t_pre = time.perf_counter()

        outputs = detector._session.run(None, {detector._input_name: blob})
        t_infer = time.perf_counter()

        raw_dets = detector._decode_output(outputs[0], img.shape, scale, pads[0], pads[1])
        dets = filter_detections(raw_dets, settings.model.confidence_threshold, allowed_classes)
        final_dets = nms(dets, settings.model.nms_iou_threshold)
        t_post = time.perf_counter()

        preprocess_times.append((t_pre - t0) * 1000.0)
        inference_times.append((t_infer - t_pre) * 1000.0)
        postprocess_times.append((t_post - t_infer) * 1000.0)
        total_times.append((t_post - t0) * 1000.0)

    def stats(arr):
        return {
            "avg": np.mean(arr),
            "p50": np.percentile(arr, 50),
            "p95": np.percentile(arr, 95),
            "p99": np.percentile(arr, 99),
            "min": np.min(arr),
            "max": np.max(arr),
        }

    s_pre = stats(preprocess_times)
    s_inf = stats(inference_times)
    s_pst = stats(postprocess_times)
    s_tot = stats(total_times)

    print("-" * 65)
    print(f"{'Stage':<18} | {'Avg (ms)':<9} | {'P50 (ms)':<9} | {'P95 (ms)':<9} | {'P99 (ms)':<9}")
    print("-" * 65)
    print(f"{'1. Pre-process':<18} | {s_pre['avg']:>7.2f}ms | {s_pre['p50']:>7.2f}ms | {s_pre['p95']:>7.2f}ms | {s_pre['p99']:>7.2f}ms")
    print(f"{'2. ONNX Inference':<18} | {s_inf['avg']:>7.2f}ms | {s_inf['p50']:>7.2f}ms | {s_inf['p95']:>7.2f}ms | {s_inf['p99']:>7.2f}ms")
    print(f"{'3. Post-process/NMS':<18} | {s_pst['avg']:>7.2f}ms | {s_pst['p50']:>7.2f}ms | {s_pst['p95']:>7.2f}ms | {s_pst['p99']:>7.2f}ms")
    print("-" * 65)
    print(f"{'TOTAL PIPELINE':<18} | {s_tot['avg']:>7.2f}ms | {s_tot['p50']:>7.2f}ms | {s_tot['p95']:>7.2f}ms | {s_tot['p99']:>7.2f}ms")
    print("-" * 65)
    fps = 1000.0 / s_tot['avg'] if s_tot['avg'] > 0 else 0
    print(f"[*] Pure Inference Throughput: {fps:.1f} FPS")
    print("=" * 65)


def benchmark_live_api(url: str, fps: float, duration: float):
    """Measures End-to-End HTTP roundtrip and server latency in ms."""
    print("=" * 65)
    print(f"  LIVE END-TO-END API BENCHMARK -> {url}")
    print("=" * 65)

    client = httpx.Client(timeout=5.0)

    # Check health first
    try:
        status_resp = client.get("http://127.0.0.1:8002/od/status")
        print(f"[*] OD Service Status: {status_resp.json()}")
    except Exception as e:
        print(f"[!] Could not connect to OD Service on {url}. Is 'python -m od_service.main' running?")
        return

    interval = 1.0 / fps
    total_frames = int(duration * fps)
    print(f"[*] Sending {total_frames} frames @ {fps} FPS...")

    http_rtts = []

    for i in range(total_frames):
        t_capture = time.time()
        # Synthetic frame
        img = np.full((480, 640, 3), (i * 5) % 255, dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", img)
        jpeg_bytes = buf.tobytes()

        files = {"image": ("frame.jpg", jpeg_bytes, "image/jpeg")}
        data = {"frame_id": i, "timestamp": t_capture}

        t_send = time.perf_counter()
        resp = client.post(url, data=data, files=files)
        rtt_ms = (time.perf_counter() - t_send) * 1000.0
        http_rtts.append(rtt_ms)

        if resp.status_code == 202:
            body = resp.json()
            warn = body.get("last_warning")
            lvl = warn.get("level") if warn else "None"
            print(f"[Frame {i:03d}] HTTP RTT: {rtt_ms:5.1f}ms | Last Warning: {lvl:<5}")
        else:
            print(f"[Frame {i:03d}] Error {resp.status_code}")

        elapsed = time.time() - t_capture
        if elapsed < interval:
            time.sleep(interval - elapsed)

    print("\n" + "-" * 65)
    print("  LIVE BENCHMARK RESULTS")
    print("-" * 65)
    print(f"Total Frames Sent: {len(http_rtts)}")
    print(f"HTTP RTT Average: {np.mean(http_rtts):.2f} ms")
    print(f"HTTP RTT P50:     {np.percentile(http_rtts, 50):.2f} ms")
    print(f"HTTP RTT P95:     {np.percentile(http_rtts, 95):.2f} ms")
    print(f"HTTP RTT P99:     {np.percentile(http_rtts, 99):.2f} ms")

    try:
        metrics = client.get("http://127.0.0.1:8002/od/metrics").json()
        print("-" * 65)
        print("  SERVER INTERNAL METRICS")
        print("-" * 65)
        print(f"FPS Received:            {metrics.get('fps_received')}")
        print(f"FPS Processed:           {metrics.get('fps_processed')}")
        print(f"Frames Dropped:          {metrics.get('frames_dropped')}")
        print(f"Frames Filtered (MAD):   {metrics.get('frames_filtered')}")
        print(f"Server Inference Latency: {metrics.get('inference_latency_ms')}")
        print(f"Server Total Latency:     {metrics.get('total_latency_ms')}")
    except Exception:
        pass
    print("=" * 65)


def benchmark_webcam(camera_idx: int, url: str, target_fps: float = 5.0):
    """
    Streams live webcam to OD Service at target FPS (e.g. 5 FPS matching smart glasses).
    Uses a background worker thread for HTTP requests to ensure 60fps smooth UI rendering.
    """
    print(f"[*] Opening webcam {camera_idx}...")
    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        print(f"[!] Could not open webcam {camera_idx}")
        return

    # Check connection first
    client = httpx.Client(timeout=5.0)
    try:
        status = client.get("http://127.0.0.1:8002/od/status").json()
        print(f"[*] Connected to OD Service: {status.get('status')} (model_loaded={status.get('model_loaded')})")
    except Exception as e:
        print(f"[!] Warning: OD Service not reachable on http://127.0.0.1:8002. Is 'python -m od_service.main' running?")

    # State shared between webcam capture and sender thread
    lock = threading.Lock()
    latest_frame_data = {"frame": None, "id": 0}
    shared_result = {
        "status_text": "CONNECTING...",
        "level": "SAFE",
        "rtt_ms": 0.0,
        "class": "none",
        "direction": "CENTER",
        "risk_score": 0.0,
        "running": True
    }

    def sender_worker():
        frame_interval = 1.0 / max(1.0, target_fps)
        last_send_time = 0.0

        while shared_result["running"]:
            now = time.time()
            if now - last_send_time < frame_interval:
                time.sleep(0.01)
                continue

            with lock:
                curr_frame = latest_frame_data["frame"]
                curr_id = latest_frame_data["id"]

            if curr_frame is None:
                time.sleep(0.01)
                continue

            last_send_time = now
            t_cap = time.time()

            # Resize to standard 640x480 for fast encoding
            resized = cv2.resize(curr_frame, (640, 480), interpolation=cv2.INTER_AREA)
            _, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 75])
            jpeg_bytes = buf.tobytes()

            files = {"image": ("frame.jpg", jpeg_bytes, "image/jpeg")}
            data = {"frame_id": curr_id, "timestamp": t_cap}

            t0 = time.perf_counter()
            try:
                resp = client.post(url, data=data, files=files)
                rtt = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 202:
                    body = resp.json()
                    warn = body.get("last_warning")
                    with lock:
                        shared_result["rtt_ms"] = rtt
                        if warn:
                            shared_result["level"] = warn.get("level", "SAFE")
                            shared_result["class"] = warn.get("class") or "none"
                            shared_result["direction"] = warn.get("direction", "CENTER")
                            shared_result["risk_score"] = warn.get("risk_score", 0.0)
                            shared_result["status_text"] = f"{shared_result['level']} ({shared_result['class']}) - {shared_result['direction']}"
                        else:
                            shared_result["status_text"] = "INITIALIZING..."
                else:
                    with lock:
                        shared_result["status_text"] = f"HTTP {resp.status_code}"
            except Exception as exc:
                with lock:
                    shared_result["status_text"] = "CONNECTION ERROR"

    sender_thread = threading.Thread(target=sender_worker, daemon=True)
    sender_thread.start()

    print("[*] Live visual HUD running. Press 'q' in video window to exit.")
    frame_id = 0
    fps_counter = 0
    last_fps_time = time.time()
    display_fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        with lock:
            latest_frame_data["frame"] = frame.copy()
            latest_frame_data["id"] = frame_id

        # Calculate display FPS
        fps_counter += 1
        if time.time() - last_fps_time >= 1.0:
            display_fps = fps_counter / (time.time() - last_fps_time)
            fps_counter = 0
            last_fps_time = time.time()

        # Read shared status
        with lock:
            lvl = shared_result["level"]
            st_text = shared_result["status_text"]
            rtt = shared_result["rtt_ms"]
            risk = shared_result["risk_score"]

        # Overlay HUD on display frame
        h, w = frame.shape[:2]
        # Top banner
        banner_color = (0, 160, 0) if lvl == "SAFE" else ((0, 140, 255) if lvl == "LOW" else (0, 0, 220))
        if st_text == "CONNECTION ERROR":
            banner_color = (50, 50, 50)

        cv2.rectangle(frame, (0, 0), (w, 65), banner_color, -1)
        cv2.putText(frame, f"OD State: {st_text}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(frame, f"HTTP RTT: {rtt:.1f} ms | Risk: {risk:.2f} | OD Stream: {target_fps} FPS | Camera: {display_fps:.0f} FPS",
                    (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1)

        # Draw walking corridor guide lines (trapezoid tilted to left for right-temple camera)
        cx1_top = int(0.25 * w)
        cx2_top = int(0.75 * w)
        cx1_bottom = int(0.12 * w)
        cx2_bottom = int(0.72 * w)
        cv2.line(frame, (cx1_top, 70), (cx1_bottom, h), (255, 255, 0), 2)
        cv2.line(frame, (cx2_top, 70), (cx2_bottom, h), (255, 255, 0), 2)
        cv2.putText(frame, "Walking Path (Offset Corrected)", (cx1_bottom + 10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

        cv2.imshow("VisionCare Smart-Glasses OD Live Test", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    shared_result["running"] = False
    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Latency and Performance Benchmark for OD Service")
    parser.add_argument("--mode", type=str, choices=["standalone", "live", "webcam"], default="standalone",
                        help="Benchmark mode: 'standalone' (pure ONNX), 'live' (HTTP end-to-end), 'webcam' (live camera test)")
    parser.add_argument("--runs", type=int, default=100, help="Number of iterations for standalone benchmark")
    parser.add_argument("--fps", type=float, default=5.0, help="Target FPS for live/webcam streaming (default: 5.0 FPS)")
    parser.add_argument("--duration", type=float, default=10.0, help="Duration in seconds for live benchmark")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8002/od/frame", help="OD service endpoint")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index")
    args = parser.parse_args()

    if args.mode == "standalone":
        benchmark_standalone(runs=args.runs)
    elif args.mode == "live":
        benchmark_live_api(url=args.url, fps=args.fps, duration=args.duration)
    elif args.mode == "webcam":
        benchmark_webcam(camera_idx=args.camera, url=args.url, target_fps=args.fps)


if __name__ == "__main__":
    main()

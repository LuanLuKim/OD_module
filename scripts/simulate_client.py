"""
Simulation Client for Testing OD Service.

Simulates the Main Application extracting JPEG frames and sending them
via HTTP POST to the OD Service running on http://127.0.0.1:8002/od/frame.

Usage:
    python scripts/simulate_client.py --fps 5 --duration 10
"""
import argparse
import time
import cv2
import numpy as np
import httpx

def generate_synthetic_frame(frame_id: int, w: int = 640, h: int = 480) -> bytes:
    """Generate a test image with moving objects."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Background gradient
    img[:, :] = (30, 30, 30)

    # Simulated person walking closer: bounding box expands over time
    progress = (frame_id % 50) / 50.0
    scale = 0.2 + 0.6 * progress
    box_w = int(w * 0.3 * scale)
    box_h = int(h * 0.8 * scale)
    cx = int(w * 0.5)
    cy = int(h * 0.5 + h * 0.2 * progress)

    x1 = max(0, cx - box_w // 2)
    y1 = max(0, cy - box_h // 2)
    x2 = min(w, cx + box_w // 2)
    y2 = min(h, cy + box_h // 2)

    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), -1)
    cv2.putText(img, f"Frame {frame_id}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    success, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes()

def main():
    parser = argparse.ArgumentParser(description="Simulate client sending frames to OD Service")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8002/od/frame", help="OD Service endpoint")
    parser.add_argument("--fps", type=float, default=5.0, help="Frames per second to send")
    parser.add_argument("--duration", type=float, default=10.0, help="Duration in seconds")
    args = parser.parse_args()

    interval = 1.0 / args.fps
    total_frames = int(args.duration * args.fps)

    print(f"Starting simulation: sending {total_frames} frames to {args.url} at {args.fps} FPS...")
    client = httpx.Client(timeout=2.0)

    for i in range(total_frames):
        t_capture = time.time()
        jpeg_bytes = generate_synthetic_frame(i)

        files = {"image": ("frame.jpg", jpeg_bytes, "image/jpeg")}
        data = {"frame_id": i, "timestamp": t_capture}

        try:
            t0 = time.perf_counter()
            resp = client.post(args.url, data=data, files=files)
            lat_ms = (time.perf_counter() - t0) * 1000.0

            if resp.status_code == 202:
                payload = resp.json()
                warning = payload.get("last_warning")
                lvl = warning.get("level") if warning else "None"
                print(f"[Frame {i:03d}] Sent in {lat_ms:5.1f}ms | OD response status: {resp.status_code} | Last Warning Level: {lvl}")
            else:
                print(f"[Frame {i:03d}] Error: HTTP {resp.status_code} - {resp.text}")
        except Exception as e:
            print(f"[Frame {i:03d}] Request failed: {e}")

        time.sleep(max(0, interval - (time.time() - t_capture)))

    print("\nChecking final status and metrics from OD service...")
    try:
        status_resp = client.get("http://127.0.0.1:8002/od/status")
        metrics_resp = client.get("http://127.0.0.1:8002/od/metrics")
        print("Status:", status_resp.json())
        print("Metrics:", metrics_resp.json())
    except Exception as e:
        print(f"Failed to fetch metrics: {e}")

if __name__ == "__main__":
    main()

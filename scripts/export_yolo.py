"""
Helper script to export YOLO11n / YOLOv8n to ONNX format for OD Service.

Usage:
    python scripts/export_yolo.py --model yolo11n.pt --imgsz 640
"""
import argparse
import shutil
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Export YOLO model to ONNX")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="YOLO checkpoint (e.g. yolo11n.pt or yolov8n.pt)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--output-dir", type=str, default="od_service/models", help="Destination folder for exported .onnx")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("Please install ultralytics first: pip install ultralytics")
        return

    print(f"Loading {args.model}...")
    model = YOLO(args.model)

    print(f"Exporting to ONNX format (imgsz={args.imgsz})...")
    exported_path = model.export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=True)

    dest_dir = Path(args.output_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_file = dest_dir / "yolo11n.onnx"

    shutil.move(str(exported_path), str(dest_file))
    print(f"Successfully exported and moved ONNX model to: {dest_file}")

if __name__ == "__main__":
    main()

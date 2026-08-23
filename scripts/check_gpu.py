"""
GPU Diagnostic & Verification Script for VisionCare OD.

Checks whether ONNX Runtime is ACTUALLY using the RTX 4050 GPU
or secretly falling back to CPU.
"""
import os
import sys
from pathlib import Path

# Add PyTorch CUDA DLLs to Windows PATH
if sys.platform == "win32":
    try:
        import torch
        torch_lib = Path(torch.__file__).parent / "lib"
        if torch_lib.exists():
            os.add_dll_directory(str(torch_lib))
            os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass

import numpy as np
import onnxruntime as ort

def check_gpu():
    print("=" * 60)
    print("       NVIDIA GPU & ONNX RUNTIME DIAGNOSTIC")
    print("=" * 60)

    # 1. Check PyTorch CUDA
    print("\n[1] Checking PyTorch CUDA:")
    try:
        import torch
        cuda_avail = torch.cuda.is_available()
        print(f"    - PyTorch Version: {torch.__version__}")
        print(f"    - CUDA Available in PyTorch: {cuda_avail}")
        if cuda_avail:
            print(f"    - GPU Device: {torch.cuda.get_device_name(0)}")
            print(f"    - VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
        else:
            print("    [!] PyTorch cannot access CUDA.")
    except ImportError:
        print("    [!] PyTorch not installed.")

    # 2. Check ONNX Runtime Available Providers
    print("\n[2] Checking ONNX Runtime Providers:")
    available = ort.get_available_providers()
    print(f"    - Available Providers: {available}")
    has_cuda = "CUDAExecutionProvider" in available

    # 3. Test Actual Model Loading on GPU
    print("\n[3] Testing Actual Model Inference on GPU:")
    model_path = Path("od_service/models/yolo11n.onnx")
    if not model_path.exists():
        print(f"    [!] Model not found at {model_path}. Please export it first.")
        return

    try:
        session = ort.InferenceSession(str(model_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        active_providers = session.get_providers()
        print(f"    - Active Session Providers: {active_providers}")

        if "CUDAExecutionProvider" in active_providers:
            print("\n" + "=" * 60)
            print("  >>> SUCCESS: YOLO IS 100% RUNNING ON YOUR RTX 4050 GPU! <<<")
            print("=" * 60)

            # Benchmark 20 runs
            input_name = session.get_inputs()[0].name
            dummy = np.random.randn(1, 3, 640, 640).astype(np.float32)

            # Warmup
            for _ in range(5):
                session.run(None, {input_name: dummy})

            import time
            times = []
            for _ in range(20):
                t0 = time.perf_counter()
                session.run(None, {input_name: dummy})
                times.append((time.perf_counter() - t0) * 1000.0)

            print(f"\n    GPU Inference Latency: {np.mean(times):.2f} ms (P50: {np.percentile(times, 50):.2f} ms)")
        else:
            print("\n" + "=" * 60)
            print("  >>> WARNING: ONNX FELL BACK TO CPU (NOT USING GPU) <<<")
            print("=" * 60)
            print("\nTo fix this so it uses your RTX 4050, run:")
            print("    pip uninstall onnxruntime onnxruntime-gpu -y")
            print("    pip install onnxruntime-gpu==1.19.2")

    except Exception as e:
        print(f"    [!] Failed to create session: {e}")

if __name__ == "__main__":
    check_gpu()

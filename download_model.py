"""
download_model.py
-----------------
Downloads the YOLOv8n ONNX model needed for object detection.
Run this once before using object detection mode.

    python download_model.py
"""

import os
import sys
import json
import urllib.request

MODEL_DIR  = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "yolov8n.onnx")

# Multiple mirror URLs to try in order
URLS = [
    # Ultralytics GitHub releases (various tags)
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.onnx",
    "https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8n.onnx",
    "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.onnx",
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.onnx",
    # Community mirror on HuggingFace
    "https://huggingface.co/Ultralytics/assets/resolve/main/yolov8n.onnx",
    # yoobright mirror (verified public ONNX model)
    "https://github.com/yoobright/yolo-onnx/raw/master/yolov8n.onnx",
]


def _progress(block, block_size, total):
    done = block * block_size
    if total > 0:
        pct  = min(done * 100 // total, 100)
        done_mb  = done / 1024 / 1024
        total_mb = total / 1024 / 1024
        bar  = "█" * (pct // 5) + "░" * (20 - pct // 5)
        print(f"\r  [{bar}] {pct}%  {done_mb:.1f}/{total_mb:.1f} MB", end="", flush=True)
    else:
        print(f"\r  Downloaded {done//1024} KB …", end="", flush=True)


def download():
    os.makedirs(MODEL_DIR, exist_ok=True)

    if os.path.exists(MODEL_PATH):
        size_mb = os.path.getsize(MODEL_PATH) / 1024 / 1024
        print(f"[INFO] Model already exists: {MODEL_PATH}  ({size_mb:.1f} MB)")
        print("[INFO] Nothing to do. You can run  python app.py  now.")
        return True

    print("[INFO] YOLOv8n ONNX model not found. Trying to download …\n")

    for url in URLS:
        print(f"  Trying: {url}")
        try:
            urllib.request.urlretrieve(url, MODEL_PATH, _progress)
            print()  # newline after progress bar
            size_mb = os.path.getsize(MODEL_PATH) / 1024 / 1024
            if size_mb < 1.0:
                # Too small — likely an HTML error page, not the real model
                os.remove(MODEL_PATH)
                print(f"  [SKIP] Response too small ({size_mb:.2f} MB), trying next URL …\n")
                continue
            print(f"\n[OK] Model saved → {MODEL_PATH}  ({size_mb:.1f} MB)")
            return True
        except Exception as e:
            if os.path.exists(MODEL_PATH):
                os.remove(MODEL_PATH)
            print(f"\n  [FAIL] {e}\n")
            continue

    # All URLs failed — try auto-export via ultralytics if installed
    print("\n[INFO] All direct downloads failed. Trying ultralytics export …")
    try:
        from ultralytics import YOLO
        print("  Exporting yolov8n.pt → yolov8n.onnx …")
        model = YOLO("yolov8n.pt")
        model.export(format="onnx", imgsz=640, simplify=True)
        # Find the exported file
        import glob, shutil
        found = glob.glob("yolov8n.onnx") + glob.glob("**\\yolov8n.onnx", recursive=True)
        if found:
            shutil.move(found[0], MODEL_PATH)
            print(f"[OK] Exported model saved → {MODEL_PATH}")
            return True
    except ImportError:
        pass
    except Exception as e:
        print(f"  Export failed: {e}")

    print("\n[ERROR] Could not download the model automatically.")
    print("  Please manually download yolov8n.onnx from:")
    print("  https://github.com/ultralytics/assets/releases")
    print(f"  and place it at:  {MODEL_PATH}")
    return False


if __name__ == "__main__":
    ok = download()
    if ok:
        # Quick verify with onnxruntime
        print("\n[INFO] Verifying model with onnxruntime …")
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
            inp  = sess.get_inputs()[0]
            print(f"  Input : {inp.name}  shape={inp.shape}  type={inp.type}")
            print("  [OK] Model is valid and ready to use.")
            print("\nRun the app now:")
            print("  python app.py")
            print("\nPress TAB inside the app to switch to Object Detection mode.")
        except Exception as e:
            print(f"  [WARN] Verification failed: {e}")
    sys.exit(0 if ok else 1)

"""
object_detector.py
------------------
Real-time object detection using YOLOv8-nano exported to ONNX format.
Runs on CPU via onnxruntime — NO PyTorch / no GPU required.

Model:  yolov8n.onnx  (~12 MB, auto-downloaded on first run)
Speed:  ~15–25 FPS on a modern CPU at 640×640 input

Detects 80 COCO classes including bottles, cups, phones, laptops,
keyboards, chairs, books, scissors, clocks, and more.

Usage
-----
    from utils.object_detector import ObjectDetector
    od = ObjectDetector()
    detections = od.detect(frame)       # list[Detection]
    frame      = od.draw(frame, detections)
"""

import os
import urllib.request
import numpy as np
import cv2

# ── COCO class names ─────────────────────────────────────────────────────────
COCO_CLASSES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck",
    "boat","traffic light","fire hydrant","stop sign","parking meter","bench",
    "bird","cat","dog","horse","sheep","cow","elephant","bear","zebra",
    "giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove",
    "skateboard","surfboard","tennis racket","bottle","wine glass","cup",
    "fork","knife","spoon","bowl","banana","apple","sandwich","orange",
    "broccoli","carrot","hot dog","pizza","donut","cake","chair","couch",
    "potted plant","bed","dining table","toilet","tv","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink",
    "refrigerator","book","clock","vase","scissors","teddy bear",
    "hair drier","toothbrush",
]

# ── Human-friendly display names ─────────────────────────────────────────────
FRIENDLY_NAMES = {
    "cell phone":   "Phone / Earbuds",
    "remote":       "Remote Control",
    "bottle":       "Bottle",
    "cup":          "Cup / Mug",
    "laptop":       "Laptop",
    "keyboard":     "Keyboard",
    "mouse":        "Mouse",
    "tv":           "Monitor / TV",
    "book":         "Book / Notebook",
    "scissors":     "Scissors",
    "clock":        "Clock / Watch",
    "chair":        "Chair",
    "couch":        "Couch / Sofa",
    "backpack":     "Backpack / Bag",
    "handbag":      "Handbag",
    "tie":          "Tie",
    "umbrella":     "Umbrella",
    "vase":         "Vase",
    "potted plant": "Plant",
    "bowl":         "Bowl",
    "toothbrush":   "Toothbrush",
    "hair drier":   "Hair Dryer",
    "teddy bear":   "Soft Toy",
    "microwave":    "Microwave",
    "oven":         "Oven",
    "refrigerator": "Fridge",
    "sink":         "Sink",
    "toaster":      "Toaster",
    "dining table": "Table / Desk",
    "bed":          "Bed",
    "fork":         "Fork",
    "knife":        "Knife",
    "spoon":        "Spoon",
    "wine glass":   "Glass",
    "banana":       "Banana",
    "apple":        "Apple",
    "sandwich":     "Sandwich",
    "pizza":        "Pizza",
    "donut":        "Donut",
    "cake":         "Cake",
    "person":       "Person",
}

# ── Colour palette (BGR) ─────────────────────────────────────────────────────
_PALETTE = [
    (0, 220, 110), (0, 180, 255), (220, 80, 220), (255, 200, 0),
    (0, 255, 200), (255, 80,  80), (180, 0, 255), (200, 255,  0),
]

def _class_color(class_id: int) -> tuple:
    return _PALETTE[class_id % len(_PALETTE)]

# ── ONNX model URL (official YOLOv8n export from Ultralytics releases) ───────
MODEL_URL  = "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.onnx"
MODEL_DIR  = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "yolov8n.onnx")


def _download_model():
    """Download yolov8n.onnx if not already present."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    if os.path.exists(MODEL_PATH):
        return True
    print(f"[ObjectDetector] Downloading YOLOv8n ONNX model (~12 MB) …")
    try:
        def _progress(block, block_size, total):
            done = block * block_size
            if total > 0:
                pct = min(done * 100 // total, 100)
                print(f"\r  {pct}% ({done//1024} KB / {total//1024} KB)", end="", flush=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, _progress)
        print(f"\n[ObjectDetector] Model saved → {MODEL_PATH}")
        return True
    except Exception as e:
        print(f"\n[ObjectDetector] Download failed: {e}")
        return False


# ── Detection dataclass ───────────────────────────────────────────────────────
class Detection:
    __slots__ = ("class_id","label","friendly","confidence","x1","y1","x2","y2")

    def __init__(self, class_id, label, confidence, x1, y1, x2, y2):
        self.class_id   = class_id
        self.label      = label
        self.friendly   = FRIENDLY_NAMES.get(label, label.title())
        self.confidence = float(confidence)
        self.x1 = int(x1); self.y1 = int(y1)
        self.x2 = int(x2); self.y2 = int(y2)

    @property
    def cx(self): return (self.x1 + self.x2) // 2
    @property
    def cy(self): return (self.y1 + self.y2) // 2


# ── ObjectDetector ────────────────────────────────────────────────────────────
class ObjectDetector:
    """
    YOLOv8-nano object detector using ONNX Runtime (no PyTorch needed).

    Parameters
    ----------
    conf_thresh : Minimum confidence to keep a detection (default 0.45)
    iou_thresh  : NMS IoU threshold (default 0.45)
    input_size  : Model input resolution, must be multiple of 32 (default 640)
    """

    INPUT_SIZE = 640

    def __init__(
        self,
        conf_thresh: float = 0.45,
        iou_thresh:  float = 0.45,
        input_size:  int   = 640,
    ):
        self.conf_thresh = conf_thresh
        self.iou_thresh  = iou_thresh
        self.INPUT_SIZE  = input_size
        self._session    = None
        self._input_name = None

        if _download_model():
            self._load_session()

    def _load_session(self):
        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.log_severity_level = 3          # suppress verbose logs
            self._session    = ort.InferenceSession(
                MODEL_PATH,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name
            print("[ObjectDetector] ONNX session ready.")
        except ImportError:
            print("[ObjectDetector] onnxruntime not installed. Run: pip install onnxruntime")
        except Exception as e:
            print(f"[ObjectDetector] Failed to load ONNX model: {e}")

    def is_ready(self) -> bool:
        return self._session is not None

    # ── Preprocessing ─────────────────────────────────────────────────────────
    def _preprocess(self, frame: np.ndarray):
        """Letterbox resize → float32 NCHW tensor, return (tensor, scale, pad)."""
        ih, iw = frame.shape[:2]
        s   = self.INPUT_SIZE / max(ih, iw)
        nh  = int(round(ih * s))
        nw  = int(round(iw * s))
        img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

        # Pad to square
        top    = (self.INPUT_SIZE - nh) // 2
        bottom = self.INPUT_SIZE - nh - top
        left   = (self.INPUT_SIZE - nw) // 2
        right  = self.INPUT_SIZE - nw - left
        img = cv2.copyMakeBorder(img, top, bottom, left, right,
                                  cv2.BORDER_CONSTANT, value=(114, 114, 114))

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))[np.newaxis]   # NCHW
        return img, s, (left, top)

    # ── Postprocessing ────────────────────────────────────────────────────────
    def _postprocess(
        self,
        output:   np.ndarray,
        scale:    float,
        pad:      tuple,
        orig_hw:  tuple,
    ) -> list[Detection]:
        """
        output shape: (1, 84, 8400)  — [cx, cy, w, h, cls0..cls79] × 8400 anchors
        """
        preds = output[0]               # (84, 8400)
        preds = preds.T                 # (8400, 84)

        boxes     = preds[:, :4]        # cx, cy, w, h  (in INPUT_SIZE space)
        scores    = preds[:, 4:]        # (8400, 80) class scores

        class_ids = scores.argmax(axis=1)
        confs     = scores[np.arange(len(scores)), class_ids]

        # Filter by threshold
        mask  = confs >= self.conf_thresh
        boxes = boxes[mask]
        confs = confs[mask]
        class_ids = class_ids[mask]

        if len(boxes) == 0:
            return []

        # cx,cy,w,h → x1,y1,x2,y2  (still in padded INPUT_SIZE space)
        x1 = boxes[:, 0] - boxes[:, 2] / 2
        y1 = boxes[:, 1] - boxes[:, 3] / 2
        x2 = boxes[:, 0] + boxes[:, 2] / 2
        y2 = boxes[:, 1] + boxes[:, 3] / 2

        # Remove padding and rescale to original frame size
        lpad, tpad = pad
        orig_h, orig_w = orig_hw
        x1 = ((x1 - lpad) / scale).clip(0, orig_w)
        y1 = ((y1 - tpad) / scale).clip(0, orig_h)
        x2 = ((x2 - lpad) / scale).clip(0, orig_w)
        y2 = ((y2 - tpad) / scale).clip(0, orig_h)

        # NMS
        keep = cv2.dnn.NMSBoxes(
            bboxes=np.stack([x1, y1, x2-x1, y2-y1], axis=1).tolist(),
            scores=confs.tolist(),
            score_threshold=self.conf_thresh,
            nms_threshold=self.iou_thresh,
        )
        if len(keep) == 0:
            return []
        keep = keep.flatten()

        detections = []
        for i in keep:
            cid   = int(class_ids[i])
            label = COCO_CLASSES[cid] if cid < len(COCO_CLASSES) else "unknown"
            detections.append(Detection(
                cid, label, float(confs[i]),
                float(x1[i]), float(y1[i]),
                float(x2[i]), float(y2[i]),
            ))

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    # ── Public API ────────────────────────────────────────────────────────────
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run YOLOv8 inference on a BGR frame. Returns list of Detection."""
        if not self.is_ready():
            return []
        tensor, scale, pad = self._preprocess(frame)
        outputs = self._session.run(None, {self._input_name: tensor})
        return self._postprocess(outputs[0], scale, pad, frame.shape[:2])

    def draw(
        self,
        frame:      np.ndarray,
        detections: list[Detection],
        show_conf:  bool = True,
    ) -> np.ndarray:
        """Draw bounding boxes + labels onto frame (in-place). Returns frame."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        for det in detections:
            color = _class_color(det.class_id)
            # Box
            cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)
            # Label
            txt = f"{det.friendly}  {det.confidence*100:.0f}%" if show_conf else det.friendly
            (tw, th), bl = cv2.getTextSize(txt, font, 0.6, 2)
            lx = det.x1
            ly = max(det.y1 - 6, th + 4)
            cv2.rectangle(frame, (lx, ly-th-4), (lx+tw+8, ly+bl+2), color, -1)
            cv2.putText(frame, txt, (lx+4, ly), font, 0.6, (15,15,15), 2, cv2.LINE_AA)
        return frame

"""
app.py
------
Dual-mode real-time tracker:
  • MODE 1 – Hand Sign Language  (MediaPipe + rule/ML recogniser)
  • MODE 2 – Object Detection    (YOLOv8-nano — bottles, earbuds, laptops …)

Controls (universal)
--------------------
  TAB       – Switch between Hand Sign and Object Detection modes
  Q / ESC   – Quit
  P         – Screenshot → assets/

Hand Sign mode controls
-----------------------
  SPACE     – Append current gesture to sentence
  BACKSPACE – Remove last word from sentence
  C         – Clear sentence
  S         – Toggle skeleton overlay
  M         – Toggle ML / rule-based engine
  F         – Freeze/unfreeze frame

Object Detection mode controls
-------------------------------
  +  /  =   – Raise confidence threshold (+5 %)
  -         – Lower confidence threshold (-5 %)
  L         – Toggle detection labels on/off

Run
---
    python app.py
    python app.py --camera 1
    python app.py --width 1280 --height 720
    python app.py --mode object          # start in object detection mode
    python app.py --no-ml                # hand sign rule-based only
"""

import argparse
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from utils.hand_tracker      import HandTracker
from utils.gesture_recognizer import GestureRecognizer
from utils.object_detector   import ObjectDetector

# ── Colour palette (BGR) ──────────────────────────────────────────────────────
CLR_BG       = (20,  20,  20)
CLR_GREEN    = (0,  220, 110)
CLR_AMBER    = (0,  180, 255)
CLR_RED      = (60,  60, 230)
CLR_WHITE    = (255, 255, 255)
CLR_DARK     = (40,  40,  40)
CLR_PANEL    = (30,  30,  30)
CLR_CYAN     = (255, 220,   0)
CLR_PURPLE   = (220,  80, 220)

MODE_HAND   = "hand"
MODE_OBJECT = "object"


# ── Drawing helpers ───────────────────────────────────────────────────────────

def _rounded_rect(img, x, y, w, h, r, color, alpha=0.65):
    overlay = img.copy()
    cv2.rectangle(overlay, (x+r, y),   (x+w-r, y+h), color, -1)
    cv2.rectangle(overlay, (x,   y+r), (x+w,   y+h-r), color, -1)
    for cx, cy in [(x+r,y+r),(x+w-r,y+r),(x+r,y+h-r),(x+w-r,y+h-r)]:
        cv2.circle(overlay, (cx, cy), r, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)


def _text_bg(img, text, pos, scale=0.65, thick=2, fg=CLR_WHITE, bg=CLR_PANEL, pad=6):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), bl = cv2.getTextSize(text, font, scale, thick)
    x, y = pos
    cv2.rectangle(img, (x-pad, y-th-pad), (x+tw+pad, y+bl+pad), bg, -1)
    cv2.putText(img, text, (x, y), font, scale, fg, thick, cv2.LINE_AA)


def _conf_bar(img, x, y, w, h, value, label=""):
    cv2.rectangle(img, (x, y), (x+w, y+h), CLR_DARK, -1)
    fw = int(w * min(max(value, 0.0), 1.0))
    c  = CLR_GREEN if value >= 0.6 else CLR_AMBER if value >= 0.3 else CLR_RED
    if fw > 0:
        cv2.rectangle(img, (x, y), (x+fw, y+h), c, -1)
    cv2.rectangle(img, (x, y), (x+w, y+h), CLR_WHITE, 1)
    if label:
        cv2.putText(img, label, (x+w+6, y+h-2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, CLR_WHITE, 1, cv2.LINE_AA)


# ── Mode badge ────────────────────────────────────────────────────────────────

def _draw_mode_badge(frame, mode: str):
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    if mode == MODE_HAND:
        txt, clr = "  HAND SIGN MODE  ", CLR_GREEN
    else:
        txt, clr = "  OBJECT DETECT MODE  ", CLR_PURPLE

    (tw, th), _ = cv2.getTextSize(txt, font, 0.65, 2)
    bx = w//2 - tw//2 - 10
    cv2.rectangle(frame, (bx, 6), (bx+tw+20, 36), CLR_DARK, -1)
    cv2.rectangle(frame, (bx, 6), (bx+tw+20, 36), clr, 2)
    cv2.putText(frame, txt, (bx+10, 28), font, 0.65, clr, 2, cv2.LINE_AA)

    # TAB hint
    cv2.putText(frame, "TAB: switch mode", (w//2 - 70, 52),
                font, 0.42, CLR_WHITE, 1, cv2.LINE_AA)


# ── Hand Sign HUD ─────────────────────────────────────────────────────────────

def _draw_hand_hud(frame, fps, gesture, confidence, sentence,
                   hand_count, ml_mode, show_skeleton, handedness_list):
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # left panel
    _rounded_rect(frame, 8, 60, 255, 130, 10, CLR_PANEL)
    cv2.putText(frame, "HAND SIGN TRACKER", (18, 84),
                font, 0.52, CLR_GREEN, 2, cv2.LINE_AA)
    for i, txt in enumerate([
        f"Mode: {'ML' if ml_mode else 'Rule'}",
        f"Skeleton: {'ON' if show_skeleton else 'OFF'}",
        f"Hands: {hand_count}",
    ]):
        clr = CLR_AMBER if ("ON" in txt or "ML" in txt) else CLR_WHITE
        cv2.putText(frame, txt, (18, 108 + i*26), font, 0.48, clr, 1, cv2.LINE_AA)
    for j, side in enumerate(handedness_list):
        cv2.putText(frame, side, (18 + j*90, 178), font, 0.45, CLR_AMBER, 1, cv2.LINE_AA)

    # FPS
    _text_bg(frame, f"FPS {fps:.1f}", (w-110, 30), scale=0.6, fg=CLR_GREEN)

    # gesture panel
    gy = h - 180
    _rounded_rect(frame, 8, gy, 300, 165, 10, CLR_PANEL)
    cv2.putText(frame, "DETECTED GESTURE", (18, gy+24), font, 0.5, CLR_WHITE, 1, cv2.LINE_AA)
    gdisp = gesture if gesture != "UNKNOWN" else "---"
    gclr  = CLR_GREEN if gesture != "UNKNOWN" else CLR_RED
    cv2.putText(frame, gdisp, (18, gy+82), font, 1.8, gclr, 3, cv2.LINE_AA)
    cv2.putText(frame, "Confidence", (18, gy+102), font, 0.42, CLR_WHITE, 1, cv2.LINE_AA)
    _conf_bar(frame, 18, gy+108, 200, 14, confidence, f"{confidence*100:.0f}%")

    # sentence strip
    sy = h - 50
    _rounded_rect(frame, 0, sy-10, w, 60, 0, CLR_PANEL, alpha=0.85)
    cv2.putText(frame, "Sentence:", (12, sy+14), font, 0.5, CLR_AMBER, 1, cv2.LINE_AA)
    max_ch = (w-140)//14
    disp   = sentence[-max_ch:] if len(sentence) > max_ch else sentence
    cv2.putText(frame, disp+"_", (125, sy+16), font, 0.65, CLR_WHITE, 2, cv2.LINE_AA)

    # controls hint
    hints = [
        "SPACE  add gesture",
        "BKSP   remove last",
        "C      clear",
        "S      skeleton",
        "M      ML/Rule",
        "P      screenshot",
        "Q/ESC  quit",
    ]
    hx = w - 215
    _rounded_rect(frame, hx-8, 60, 215, len(hints)*22+20, 8, CLR_PANEL, alpha=0.65)
    for i, ht in enumerate(hints):
        cv2.putText(frame, ht, (hx, 80+i*22), font, 0.4, CLR_WHITE, 1, cv2.LINE_AA)


# ── Object Detection HUD ──────────────────────────────────────────────────────

def _draw_object_hud(frame, fps, detections, conf_thresh, show_labels):
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # FPS
    _text_bg(frame, f"FPS {fps:.1f}", (w-110, 30), scale=0.6, fg=CLR_PURPLE)

    # left panel — detection list
    panel_h = min(40 + len(detections)*28 + 20, h - 80)
    _rounded_rect(frame, 8, 60, 280, panel_h, 10, CLR_PANEL)
    cv2.putText(frame, f"OBJECTS DETECTED: {len(detections)}", (18, 84),
                font, 0.52, CLR_PURPLE, 2, cv2.LINE_AA)

    for i, det in enumerate(detections[:10]):   # show max 10 in list
        bar_y = 94 + i*28
        # small colour dot
        from utils.object_detector import _class_color
        c = _class_color(det.class_id)
        cv2.rectangle(frame, (18, bar_y), (26, bar_y+14), c, -1)
        cv2.putText(frame, f"{det.friendly}", (32, bar_y+12),
                    font, 0.48, CLR_WHITE, 1, cv2.LINE_AA)
        pct_txt = f"{det.confidence*100:.0f}%"
        cv2.putText(frame, pct_txt, (230, bar_y+12),
                    font, 0.45, CLR_AMBER, 1, cv2.LINE_AA)

    # conf threshold bar (bottom-left)
    by = h - 70
    _rounded_rect(frame, 8, by, 280, 56, 8, CLR_PANEL)
    cv2.putText(frame, f"Conf threshold: {conf_thresh*100:.0f}%", (18, by+20),
                font, 0.48, CLR_WHITE, 1, cv2.LINE_AA)
    _conf_bar(frame, 18, by+28, 220, 14, conf_thresh, "")
    cv2.putText(frame, "+/- to adjust", (18, by+50),
                font, 0.4, CLR_AMBER, 1, cv2.LINE_AA)

    # controls hint
    hints = [
        "+/=   raise threshold",
        "-      lower threshold",
        "L      labels on/off",
        "P      screenshot",
        "Q/ESC  quit",
    ]
    hx = w - 225
    _rounded_rect(frame, hx-8, 60, 225, len(hints)*22+20, 8, CLR_PANEL, alpha=0.65)
    for i, ht in enumerate(hints):
        cv2.putText(frame, ht, (hx, 80+i*22), font, 0.4, CLR_WHITE, 1, cv2.LINE_AA)


# ── Arg parser ────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Hand Sign + Object Detection Tracker")
    p.add_argument("--camera",  type=int,   default=0,        help="Camera index (default 0)")
    p.add_argument("--width",   type=int,   default=1280,     help="Frame width")
    p.add_argument("--height",  type=int,   default=720,      help="Frame height")
    p.add_argument("--mode",    type=str,   default="hand",
                   choices=["hand","object"], help="Starting mode (default: hand)")
    p.add_argument("--no-ml",   action="store_true",          help="Hand sign rule-based only")
    p.add_argument("--conf",    type=float, default=0.45,     help="Object detection confidence (default 0.45)")
    p.add_argument("--no-flip", action="store_true",          help="Disable frame mirror")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── camera ───────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {args.camera}.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Camera: {aw}×{ah}")

    # ── modules ───────────────────────────────────────────────────────────────
    print("[INFO] Loading Hand Sign tracker …")
    tracker    = HandTracker(max_hands=2)
    recognizer = GestureRecognizer(use_ml=not args.no_ml)

    print("[INFO] Loading Object Detector (YOLOv8) …")
    detector = ObjectDetector(conf_thresh=args.conf)

    assets_dir = os.path.join(os.path.dirname(__file__), "assets")
    os.makedirs(assets_dir, exist_ok=True)

    # ── state ─────────────────────────────────────────────────────────────────
    mode           = args.mode          # "hand" | "object"
    show_skeleton  = True
    ml_mode        = not args.no_ml and recognizer.is_ml_ready()
    show_labels    = True
    sentence       = ""
    last_gesture   = "UNKNOWN"
    last_conf      = 0.0
    obj_conf       = args.conf
    frozen         = False
    frozen_frame   = None
    space_cooldown = 0

    fps_list: list[float] = []
    prev_t   = time.time()

    print(f"\n[INFO] Starting in {'Hand Sign' if mode == MODE_HAND else 'Object Detection'} mode.")
    print("[INFO] Press TAB to switch modes. Q/ESC to quit.\n")

    # ── main loop ─────────────────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        if not args.no_flip:
            frame = cv2.flip(frame, 1)

        if frozen and frozen_frame is not None:
            frame = frozen_frame.copy()

        # ── FPS ───────────────────────────────────────────────────────────────
        now = time.time()
        fps_list.append(1.0 / (now - prev_t + 1e-8))
        if len(fps_list) > 30:
            fps_list.pop(0)
        fps    = sum(fps_list) / len(fps_list)
        prev_t = now

        # ══════════════════════════════════════════════════════════════════════
        #  HAND SIGN MODE
        # ══════════════════════════════════════════════════════════════════════
        if mode == MODE_HAND:
            frame = tracker.find_hands(frame, draw=show_skeleton)
            hand_count      = tracker.get_hand_count()
            handedness_list = []

            if hand_count > 0:
                for hi in range(hand_count):
                    side = tracker.get_handedness(hi) or "?"
                    handedness_list.append(side)

                lm = tracker.get_landmark_array(0)
                if lm is not None:
                    last_gesture, last_conf = recognizer.predict(lm)
                    bbox = tracker.get_bounding_box(frame, 0, padding=20)
                    if bbox:
                        bx, by, bw, bh = bbox
                        bc = CLR_GREEN if last_gesture != "UNKNOWN" else CLR_RED
                        cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), bc, 2)
                        _text_bg(frame, last_gesture, (bx, by-10),
                                 scale=0.7, fg=bc, bg=CLR_PANEL)
            else:
                last_gesture = "UNKNOWN"
                last_conf    = 0.0

            if space_cooldown > 0:
                space_cooldown -= 1

            _draw_hand_hud(frame, fps, last_gesture, last_conf, sentence,
                           hand_count, ml_mode, show_skeleton, handedness_list)

        # ══════════════════════════════════════════════════════════════════════
        #  OBJECT DETECTION MODE
        # ══════════════════════════════════════════════════════════════════════
        else:
            if detector.is_ready():
                detections = detector.detect(frame)
                detector.draw(frame, detections, show_conf=show_labels)
            else:
                detections = []
                cv2.putText(frame, "Object detector not available — install ultralytics",
                            (40, frame.shape[0]//2), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, CLR_RED, 2, cv2.LINE_AA)

            _draw_object_hud(frame, fps, detections, obj_conf, show_labels)

        # ── mode badge (always visible) ───────────────────────────────────────
        _draw_mode_badge(frame, mode)

        # ── render ────────────────────────────────────────────────────────────
        cv2.imshow("Vision Tracker — Hand Sign + Object Detection", frame)

        # ── keyboard ──────────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):                       # Quit
            break

        elif key == 9:                                  # TAB — switch mode
            mode = MODE_OBJECT if mode == MODE_HAND else MODE_HAND
            print(f"[INFO] Switched to {'Hand Sign' if mode==MODE_HAND else 'Object Detection'} mode.")

        elif key == ord("p"):                           # Screenshot
            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(assets_dir, f"screenshot_{ts}.png")
            cv2.imwrite(path, frame)
            print(f"[INFO] Screenshot → {path}")

        # ── Hand Sign mode keys ───────────────────────────────────────────────
        elif mode == MODE_HAND:
            if key == ord("s"):
                show_skeleton = not show_skeleton

            elif key == ord("m"):
                if recognizer.is_ml_ready():
                    ml_mode = not ml_mode
                    recognizer.use_ml = ml_mode
                    print(f"[INFO] ML mode: {'ON' if ml_mode else 'OFF'}")
                else:
                    print("[WARN] No ML model. Train with collect_data.py first.")

            elif key == ord("c"):
                sentence = ""

            elif key == ord("f"):
                frozen = not frozen
                if frozen:
                    frozen_frame = frame.copy()

            elif key == 32 and space_cooldown == 0:     # SPACE
                if last_gesture != "UNKNOWN":
                    sentence      += last_gesture + " "
                    space_cooldown = 20
                    print(f"[INFO] + '{last_gesture}' → {sentence.strip()}")

            elif key == 8:                              # BACKSPACE
                sentence = sentence.rstrip()
                if sentence:
                    sentence = sentence[:sentence.rfind(" ")+1] if " " in sentence else ""

        # ── Object Detection mode keys ────────────────────────────────────────
        elif mode == MODE_OBJECT:
            if key in (ord("+"), ord("=")):             # raise conf
                obj_conf = min(obj_conf + 0.05, 0.95)
                detector.conf_thresh = obj_conf
                print(f"[INFO] Conf threshold → {obj_conf*100:.0f}%")

            elif key == ord("-"):                       # lower conf
                obj_conf = max(obj_conf - 0.05, 0.10)
                detector.conf_thresh = obj_conf
                print(f"[INFO] Conf threshold → {obj_conf*100:.0f}%")

            elif key == ord("l"):                       # toggle labels
                show_labels = not show_labels

    # ── cleanup ───────────────────────────────────────────────────────────────
    tracker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("\n[INFO] Goodbye!")


if __name__ == "__main__":
    main()

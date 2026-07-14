"""
collect_data.py
---------------
Interactive tool for collecting hand-gesture training data and training
the Random Forest classifier used by the ML layer in GestureRecognizer.

Workflow
--------
  1. collect  – record landmark samples for each gesture label via webcam
  2. train    – load saved samples and train + save the model
  3. view     – show a summary / bar-chart of collected samples per class

Usage examples
--------------
    # Collect 200 samples for the letter A, then B, then a custom word
    python collect_data.py collect --labels A B HELLO --samples 200

    # Train the model from all saved data
    python collect_data.py train

    # View dataset statistics
    python collect_data.py view

    # Collect + train in one go
    python collect_data.py collect --labels A B C --samples 150 --auto-train
"""

import argparse
import os
import sys
import time
import csv

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from utils.hand_tracker import HandTracker
from utils.gesture_recognizer import GestureRecognizer, _normalize_landmarks

# ── paths ─────────────────────────────────────────────────────────────────────
DATA_DIR   = os.path.join(os.path.dirname(__file__), "data")
DATA_FILE  = os.path.join(DATA_DIR, "gesture_data.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "gesture_model.pkl")

os.makedirs(DATA_DIR,   exist_ok=True)
os.makedirs(os.path.join(os.path.dirname(__file__), "models"), exist_ok=True)

# ── colour palette ────────────────────────────────────────────────────────────
GREEN  = (0,  220,  90)
ORANGE = (0,  165, 255)
RED    = (60,  60, 220)
WHITE  = (255, 255, 255)
DARK   = (30,   30,  30)
CYAN   = (255, 220,   0)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def append_csv(label: str, landmark_array: np.ndarray):
    """Append one row (label + 63 floats) to the CSV dataset file."""
    write_header = not os.path.exists(DATA_FILE)
    with open(DATA_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            header = ["label"] + [f"f{i}" for i in range(63)]
            writer.writerow(header)
        writer.writerow([label] + landmark_array.tolist())


def load_csv() -> tuple[np.ndarray, np.ndarray]:
    """
    Load the CSV dataset.
    Returns (X, y) where X.shape = (n, 63) and y.shape = (n,).
    Raises FileNotFoundError if no data file exists.
    """
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            f"No dataset found at {DATA_FILE}.\n"
            "Run  python collect_data.py collect --labels <LABEL> …  first."
        )

    rows, labels = [], []
    with open(DATA_FILE, newline="") as f:
        reader = csv.reader(f)
        next(reader)    # skip header
        for row in reader:
            labels.append(row[0])
            rows.append([float(v) for v in row[1:]])

    return np.array(rows, dtype=np.float32), np.array(labels)


def dataset_summary() -> dict[str, int]:
    """Return {label: count} dict from the saved CSV."""
    if not os.path.exists(DATA_FILE):
        return {}
    counts: dict[str, int] = {}
    with open(DATA_FILE, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            counts[row[0]] = counts.get(row[0], 0) + 1
    return counts


def draw_overlay(frame, state: dict):
    """Render collection HUD onto the frame."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # ── top bar ───────────────────────────────────────────────────────────────
    cv2.rectangle(frame, (0, 0), (w, 70), DARK, -1)

    label   = state["label"]
    target  = state["target"]
    current = state["current"]
    phase   = state["phase"]   # "ready" | "collecting" | "done"

    cv2.putText(frame, f"GESTURE: {label}", (14, 28),
                font, 0.8, CYAN, 2, cv2.LINE_AA)
    cv2.putText(frame, f"Collected: {current}/{target}", (14, 56),
                font, 0.6, WHITE, 1, cv2.LINE_AA)

    # progress bar
    bar_x, bar_y, bar_w, bar_h = w // 2, 16, w // 3, 18
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    filled = int(bar_w * min(current / max(target, 1), 1.0))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h), GREEN, -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), WHITE, 1)
    pct = f"{100*current//max(target,1)}%"
    cv2.putText(frame, pct, (bar_x + bar_w + 8, bar_y + 14),
                font, 0.5, WHITE, 1, cv2.LINE_AA)

    # ── phase banner ─────────────────────────────────────────────────────────
    if phase == "ready":
        msg, clr = "HOLD GESTURE  →  Press SPACE to start", ORANGE
    elif phase == "collecting":
        msg, clr = "RECORDING … hold still!", GREEN
    else:
        msg, clr = "DONE  →  Press N for next  |  Q to quit", CYAN

    cv2.rectangle(frame, (0, h - 50), (w, h), DARK, -1)
    cv2.putText(frame, msg, (14, h - 18), font, 0.6, clr, 2, cv2.LINE_AA)

    # ── hand-detected indicator ───────────────────────────────────────────────
    hand_ok = state.get("hand_detected", False)
    ind_clr = GREEN if hand_ok else RED
    ind_txt = "Hand: DETECTED" if hand_ok else "Hand: NOT FOUND"
    cv2.putText(frame, ind_txt, (w - 230, 30),
                font, 0.55, ind_clr, 2, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
# COLLECT command
# ─────────────────────────────────────────────────────────────────────────────

def collect_mode(labels: list[str], samples_per_label: int, camera: int):
    """
    Interactive collection session.
    For each label: show preview → user presses SPACE → record samples.
    """
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {camera}.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    tracker = HandTracker(max_hands=1, detection_confidence=0.7, tracking_confidence=0.7)

    print(f"\n[INFO] Starting collection for {len(labels)} gesture(s): {labels}")
    print("[INFO] Controls: SPACE=start recording  N=next label  Q=quit\n")

    for label in labels:
        collected = 0
        phase     = "ready"

        print(f"  → Preparing label: '{label}'  (target: {samples_per_label} samples)")

        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)

            # detect hand
            frame = tracker.find_hands(frame, draw=True)
            lm    = tracker.get_landmark_array(hand_index=0)
            hand_ok = lm is not None

            # auto-collect when in "collecting" phase and hand is visible
            if phase == "collecting" and hand_ok:
                append_csv(label, lm)
                collected += 1
                if collected >= samples_per_label:
                    phase = "done"

            # render HUD
            draw_overlay(frame, {
                "label":        label,
                "target":       samples_per_label,
                "current":      collected,
                "phase":        phase,
                "hand_detected": hand_ok,
            })

            cv2.imshow("Data Collector – Hand Sign Tracker", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                print(f"\n[INFO] Collection interrupted. Saved {collected} samples for '{label}'.")
                tracker.close()
                cap.release()
                cv2.destroyAllWindows()
                return

            elif key == 32 and phase == "ready":       # SPACE → start
                phase = "collecting"
                print(f"    Recording '{label}' …")

            elif key == ord("n") or phase == "done":   # N or auto-advance
                if phase == "done" or key == ord("n"):
                    if collected > 0:
                        print(f"    Saved {collected} samples for '{label}'.")
                    break                              # move to next label

        # small pause between labels
        time.sleep(0.4)

    tracker.close()
    cap.release()
    cv2.destroyAllWindows()

    summary = dataset_summary()
    total   = sum(summary.values())
    print(f"\n[INFO] Collection complete. Total samples in dataset: {total}")
    print("  Per-class count:", {k: v for k, v in sorted(summary.items())})


# ─────────────────────────────────────────────────────────────────────────────
# TRAIN command
# ─────────────────────────────────────────────────────────────────────────────

def train_mode():
    """Load saved CSV data and train + save the Random Forest model."""
    print("\n[INFO] Loading dataset …")
    try:
        X, y = load_csv()
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    print(f"[INFO] Dataset: {len(X)} samples, {len(set(y))} classes.")

    classes, counts = np.unique(y, return_counts=True)
    print("\n  Class distribution:")
    for cls, cnt in zip(classes, counts):
        bar = "█" * (cnt // 5)
        print(f"    {cls:<15} {cnt:>5}  {bar}")

    min_count = counts.min()
    if min_count < 10:
        print(f"\n[WARN] Class '{classes[counts.argmin()]}' has only {min_count} samples. "
              "Consider collecting more for better accuracy.")

    gr = GestureRecognizer(use_ml=True, model_path=MODEL_PATH)
    gr.train_model(X, y)

    print(f"\n[INFO] Model saved → {MODEL_PATH}")
    print("[INFO] You can now run  python app.py  and press M to enable ML mode.")


# ─────────────────────────────────────────────────────────────────────────────
# VIEW command
# ─────────────────────────────────────────────────────────────────────────────

def view_mode():
    """Print dataset statistics and show a bar chart via matplotlib."""
    summary = dataset_summary()
    if not summary:
        print("[INFO] No data collected yet.")
        return

    total = sum(summary.values())
    print(f"\n[INFO] Dataset summary — {total} total samples, {len(summary)} classes:\n")
    print(f"  {'Label':<20} {'Samples':>8}  {'Bar'}")
    print("  " + "-" * 55)
    for label, count in sorted(summary.items(), key=lambda x: -x[1]):
        bar = "█" * min(count // 5, 50)
        print(f"  {label:<20} {count:>8}  {bar}")

    # Optional matplotlib chart
    try:
        import matplotlib.pyplot as plt

        labels = sorted(summary.keys())
        counts = [summary[l] for l in labels]

        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.6), 5))
        bars = ax.bar(labels, counts, color="#00DC6E", edgecolor="white", linewidth=0.5)
        ax.set_facecolor("#1a1a2e")
        fig.patch.set_facecolor("#1a1a2e")
        ax.tick_params(colors="white")
        ax.spines["bottom"].set_color("white")
        ax.spines["left"].set_color("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title("Gesture Dataset Distribution", color="white", fontsize=14, pad=12)
        ax.set_xlabel("Gesture Label", color="white")
        ax.set_ylabel("Sample Count",  color="white")

        for bar, cnt in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    str(cnt), ha="center", va="bottom", color="white", fontsize=8)

        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.show()
    except ImportError:
        print("\n[INFO] Install matplotlib to see chart:  pip install matplotlib")


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Hand Sign Language – Data Collector & Trainer",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)

    # ── collect ───────────────────────────────────────────────────────────────
    c = sub.add_parser("collect", help="Record gesture samples via webcam")
    c.add_argument(
        "--labels", "-l", nargs="+", required=True,
        help="One or more gesture labels to record (e.g. A B HELLO)",
    )
    c.add_argument(
        "--samples", "-s", type=int, default=200,
        help="Number of samples to collect per label (default: 200)",
    )
    c.add_argument(
        "--camera", "-c", type=int, default=0,
        help="Camera index (default: 0)",
    )
    c.add_argument(
        "--auto-train", action="store_true",
        help="Automatically train the model after collection finishes",
    )

    # ── train ─────────────────────────────────────────────────────────────────
    sub.add_parser("train", help="Train the Random Forest model from saved data")

    # ── view ──────────────────────────────────────────────────────────────────
    sub.add_parser("view", help="Show dataset statistics and bar chart")

    return p.parse_args()


def main():
    args = parse_args()

    if args.command == "collect":
        collect_mode(
            labels=[l.upper() for l in args.labels],
            samples_per_label=args.samples,
            camera=args.camera,
        )
        if args.auto_train:
            print("\n[INFO] Auto-training enabled …")
            train_mode()

    elif args.command == "train":
        train_mode()

    elif args.command == "view":
        view_mode()


if __name__ == "__main__":
    main()

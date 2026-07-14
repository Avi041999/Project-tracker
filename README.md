# Hand Sign Language Tracker

Real-time hand gesture recognition using your webcam. Detects ASL (American Sign Language) letters and common signs using Google MediaPipe hand landmarks with an optional trained Random Forest classifier for improved accuracy.

---

## Features

- Live webcam feed with MediaPipe hand skeleton overlay
- Two-layer recognition engine:
  - **Rule-based** — works instantly, no training needed, covers A–Z + 14 common signs
  - **ML-based** — Random Forest trained on your own collected data, auto-loaded when available
- Temporal smoothing (majority vote) to eliminate flickering predictions
- Sentence builder — press SPACE to compose words from detected gestures
- Full HUD: gesture label, confidence bar, FPS counter, controls hint
- Data collector + trainer pipeline for custom gestures
- Screenshot capture with timestamp

---

## Project Structure

```
hand-sign-tracker/
├── app.py                  # Main application (live webcam)
├── collect_data.py         # Data collection + model training tool
├── requirements.txt        # Python dependencies
│
├── utils/
│   ├── hand_tracker.py     # MediaPipe wrapper (landmark detection)
│   ├── gesture_recognizer.py  # Rule-based + ML recognizer
│   └── __init__.py
│
├── models/
│   └── gesture_model.pkl   # Trained model (created after training)
│
├── data/
│   └── gesture_data.csv    # Collected landmark samples (created after collection)
│
└── assets/
    └── screenshots/        # Saved screenshots (press P in app)
```

---

## Requirements

- Python 3.10 or higher
- A working webcam
- Windows / macOS / Linux

---

## Installation

**1. Clone or download this project**

```bash
cd hand-sign-tracker
```

**2. Create a virtual environment (recommended)**

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

> MediaPipe requires Python 3.10–3.12. If you get install errors, make sure your Python version matches.

---

## Quick Start

### Run the tracker immediately (rule-based, no training needed)

```bash
python app.py
```

Show your hand to the webcam and it will start recognising gestures right away.

---

## App Controls

| Key         | Action                                      |
|-------------|---------------------------------------------|
| `SPACE`     | Add current gesture to sentence buffer      |
| `BACKSPACE` | Remove last word from sentence              |
| `C`         | Clear the sentence buffer                   |
| `S`         | Toggle hand skeleton overlay on/off         |
| `M`         | Toggle ML mode on/off (requires trained model) |
| `P`         | Save a screenshot to `assets/`              |
| `Q` / `ESC` | Quit                                        |

---

## Command-Line Options

```bash
python app.py --help

  --camera  INT     Camera index (default: 0). Use 1, 2 … for other cameras.
  --width   INT     Frame width  (default: 1280)
  --height  INT     Frame height (default: 720)
  --no-ml           Force rule-based mode only
  --flip            Mirror the frame (default: enabled)
```

**Examples**

```bash
# Use second camera at 720p
python app.py --camera 1 --width 1280 --height 720

# Rule-based only, no ML
python app.py --no-ml
```

---

## Training Your Own Model

The ML layer lets you record your own hand samples so the model learns your
specific hand size, style, and lighting conditions.

### Step 1 — Collect samples

```bash
# Collect 200 samples each for letters A, B, C
python collect_data.py collect --labels A B C --samples 200

# Collect a full A-Z alphabet (200 samples per letter)
python collect_data.py collect --labels A B C D E F G H I J K L M N O P Q R S T U V W X Y Z --samples 200

# Collect custom word signs
python collect_data.py collect --labels HELLO THANK_YOU YES NO --samples 200

# Collect and automatically train afterwards
python collect_data.py collect --labels A B C --samples 200 --auto-train
```

**Collection controls (inside the webcam window)**

| Key     | Action                              |
|---------|-------------------------------------|
| `SPACE` | Start recording for current label   |
| `N`     | Move to next label                  |
| `Q`     | Quit collection early               |

Hold your hand gesture steady in front of the camera. The green progress bar
fills as samples are recorded. The session auto-advances to the next label
when the target count is reached.

### Step 2 — Train the model

```bash
python collect_data.py train
```

This reads `data/gesture_data.csv`, trains a Random Forest classifier, prints
a classification report, and saves the model to `models/gesture_model.pkl`.

### Step 3 — Run the app with ML mode

```bash
python app.py
```

The model loads automatically. Press `M` in the app to toggle between ML and
rule-based mode.

### View dataset statistics

```bash
python collect_data.py view
```

Prints a per-class sample count and opens a bar chart (requires matplotlib).

---

## Recognised Signs (Rule-Based)

### ASL Letters

| Sign | Description              | Sign | Description            |
|------|--------------------------|------|------------------------|
| A    | Fist, thumb beside       | N    | Three fingers over thumb|
| B    | Four fingers up, thumb in| O    | Fingers form circle     |
| C    | Curved hand              | P    | Index + middle up, thumb between |
| D    | Index up, thumb touches middle | Q | Index pointing down |
| E    | Fingers bent like claws  | R    | Index + middle crossed  |
| F    | Index curled to thumb    | S    | Fist, thumb over fingers|
| G    | Index + thumb horizontal | T    | Thumb between fingers   |
| H    | Index + middle horizontal| U    | Index + middle up, together |
| I    | Pinky only up            | V    | Index + middle up (peace)|
| J    | Pinky up + circular motion| W   | Index + middle + ring up|
| K    | Index + middle + thumb up| X    | Index hooked            |
| L    | Thumb + index up (L shape)| Y   | Thumb + pinky out       |
| M    | Fist (mouth)             | Z    | Index pointing          |

### Common Signs

| Sign         | Hand Shape                          |
|--------------|-------------------------------------|
| HELLO        | Open palm, all five fingers up      |
| THANK_YOU    | Open palm moved outward             |
| YES          | Fist nodding                        |
| NO           | Index + middle snap together        |
| I_LOVE_YOU   | Thumb + index + pinky extended      |
| THUMBS_UP    | Thumb up only                       |
| THUMBS_DOWN  | Thumb pointing down                 |
| OK           | Thumb + index circle, others up     |
| PEACE        | Index + middle up (V shape)         |
| ROCK         | Index + pinky up (devil horns)      |
| CALL_ME      | Thumb + pinky up (phone hand)       |
| STOP         | Flat palm facing forward            |
| FIST         | All fingers closed                  |
| OPEN_HAND    | All fingers spread open             |

---

## How It Works

```
Webcam Frame
     │
     ▼
┌────────────────────┐
│   HandTracker      │  MediaPipe Hands
│   (21 landmarks    │  3D x,y,z per point
│    per hand)       │
└────────┬───────────┘
         │  63-float array
         ▼
┌────────────────────┐
│ GestureRecognizer  │
│                    │
│  ┌──────────────┐  │
│  │  ML Model    │  │  Random Forest (if trained)
│  │  conf≥0.60   │  │  Falls back if low confidence
│  └──────┬───────┘  │
│         │ fallback │
│  ┌──────▼───────┐  │
│  │  Rule-Based  │  │  Geometry + finger-state rules
│  └──────────────┘  │
│                    │
│  Temporal Smooth   │  Majority vote over last 5 frames
└────────┬───────────┘
         │
         ▼
    Gesture Label + Confidence
         │
         ▼
     HUD Overlay + Sentence Builder
```

---

## Tips for Better Accuracy

- **Lighting** — good, even lighting improves detection significantly
- **Background** — plain backgrounds work better than busy ones
- **Distance** — keep your hand 30–60 cm from the camera
- **Collect diverse data** — vary hand angle and position slightly during collection
- **More samples** — 300–500 samples per gesture give noticeably better ML accuracy
- **Separate similar signs** — letters like U/V and M/N/S look similar; collect more samples for those

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `Cannot open camera 0` | Try `--camera 1` or check webcam connection |
| Hand not detected | Improve lighting; keep hand fully in frame |
| MediaPipe install fails | Ensure Python 3.10–3.12; try `pip install mediapipe==0.10.14` |
| Low accuracy on letters | Train ML model with your own data |
| `No module named 'cv2'` | Run `pip install opencv-python` |
| App runs slowly | Reduce resolution: `--width 640 --height 480` |

---

## License

MIT License — free to use, modify, and distribute.

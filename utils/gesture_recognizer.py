"""
gesture_recognizer.py
---------------------
Two-layer gesture recognition system:

  Layer 1 – Rule-based:  Instant ASL static-sign recognition using finger
                          states and landmark geometry.  No training required.

  Layer 2 – ML-based:    Random-Forest classifier trained on collected
                          landmark data (63 features = 21 landmarks × x,y,z).
                          Falls back to rule-based when no model is loaded.

Usage
-----
    from utils.gesture_recognizer import GestureRecognizer
    gr = GestureRecognizer()
    label, confidence = gr.predict(landmark_array)   # numpy (63,)
"""

import os
import pickle
import math
import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _angle_between(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return the angle (degrees) at point b formed by a-b-c."""
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return math.degrees(math.acos(np.clip(cos_angle, -1.0, 1.0)))


def _normalize_landmarks(raw: np.ndarray) -> np.ndarray:
    """
    Translate so that the wrist (landmark 0) is the origin, then scale
    so that the palm size (wrist → middle-finger MCP) equals 1.
    Input shape: (63,) flat  →  reshaped to (21, 3) internally.
    """
    pts = raw.reshape(21, 3).copy()
    pts -= pts[0]                                    # translate to wrist origin
    scale = np.linalg.norm(pts[9]) + 1e-8           # wrist→middle MCP distance
    pts /= scale
    return pts.flatten()


# ---------------------------------------------------------------------------
# ASL label set  (A-Z + common words)
# ---------------------------------------------------------------------------

ASL_LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + [
    "HELLO", "THANK_YOU", "YES", "NO", "I_LOVE_YOU",
    "PEACE", "ROCK", "OK", "THUMBS_UP", "THUMBS_DOWN",
    "CALL_ME", "STOP", "FIST", "OPEN_HAND",
]


# ---------------------------------------------------------------------------
# Rule-based recogniser
# ---------------------------------------------------------------------------

class RuleBasedRecognizer:
    """
    Recognises ASL letters and common signs from landmark geometry.
    Returns (label, confidence) where confidence is always 1.0 (hard rule).
    """

    def predict(self, raw: np.ndarray) -> tuple[str, float]:
        pts = raw.reshape(21, 3)
        norm = _normalize_landmarks(raw).reshape(21, 3)

        # finger-up flags  [thumb, index, middle, ring, pinky]
        fu = self._fingers_up(pts)
        thumb, index, middle, ring, pinky = fu

        label = self._match(pts, norm, fu)
        return label, 1.0

    # ------------------------------------------------------------------
    # Finger state
    # ------------------------------------------------------------------

    def _fingers_up(self, pts: np.ndarray) -> list[int]:
        """
        Returns [thumb, index, middle, ring, pinky]  1=up, 0=down.
        pts shape: (21, 3) normalised coordinates.
        """
        up = []

        # Thumb: tip (4) x vs IP (3) x — works for right hand (mirrored cam)
        up.append(1 if pts[4][0] < pts[3][0] else 0)

        # Fingers: tip y < pip y
        for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
            up.append(1 if pts[tip][1] < pts[pip][1] else 0)

        return up

    # ------------------------------------------------------------------
    # Rule matching
    # ------------------------------------------------------------------

    def _match(
        self,
        pts: np.ndarray,
        norm: np.ndarray,
        fu: list[int],
    ) -> str:
        thumb, index, middle, ring, pinky = fu

        # ---- Common hand shapes ----------------------------------------

        # FIST  – all fingers down
        if fu == [0, 0, 0, 0, 0]:
            return "A"          # ASL 'A' is a fist with thumb beside

        # OPEN_HAND  – all fingers up
        if fu == [1, 1, 1, 1, 1]:
            # Check spread for 'B' vs open hand
            return "OPEN_HAND"

        # THUMBS_UP
        if fu == [1, 0, 0, 0, 0]:
            return "THUMBS_UP"

        # THUMBS_DOWN  – thumb down, rest curled
        if thumb == 0 and fu[1:] == [0, 0, 0, 0]:
            if pts[4][1] > pts[3][1]:   # thumb tip below IP → pointing down
                return "THUMBS_DOWN"

        # ---- Two-finger signs ------------------------------------------

        # PEACE / V  – index + middle up
        if fu == [0, 1, 1, 0, 0]:
            return "V"

        # ROCK  – index + pinky up (devil horns)
        if fu == [0, 1, 0, 0, 1]:
            return "ROCK"

        # CALL_ME  – thumb + pinky up
        if fu == [1, 0, 0, 0, 1]:
            return "CALL_ME"

        # I_LOVE_YOU  – thumb + index + pinky up
        if fu == [1, 1, 0, 0, 1]:
            return "I_LOVE_YOU"

        # ---- Three-finger signs ----------------------------------------

        # W  – index + middle + ring up
        if fu == [0, 1, 1, 1, 0]:
            return "W"

        # ---- Four-finger signs -----------------------------------------

        # B  – four fingers up, thumb folded
        if fu == [0, 1, 1, 1, 1]:
            return "B"

        # ---- OK sign  --------------------------------------------------
        # Thumb tip close to index tip, other fingers up
        if middle == 1 and ring == 1 and pinky == 1:
            dist = np.linalg.norm(norm[4] - norm[8])
            if dist < 0.25:
                return "OK"

        # ---- Individual letter rules -----------------------------------

        # C  – all fingers curled in a 'C' shape, thumb out
        if thumb == 1 and index == 0 and middle == 0 and ring == 0 and pinky == 0:
            # Check that fingertips are forward-facing (z) vs wrist
            avg_z = np.mean([pts[8][2], pts[12][2], pts[16][2], pts[20][2]])
            if avg_z < pts[0][2]:
                return "C"

        # D  – index up, thumb touches middle tip
        if fu == [0, 1, 0, 0, 0]:
            dist_thumb_mid = np.linalg.norm(norm[4] - norm[12])
            if dist_thumb_mid < 0.3:
                return "D"
            return "D"   # index only = D regardless

        # E  – all fingers bent (tips lower than 2nd knuckle) like a claw
        tips_y = [pts[t][1] for t in [8, 12, 16, 20]]
        mids_y = [pts[m][1] for m in [7, 11, 15, 19]]
        if all(ty > my for ty, my in zip(tips_y, mids_y)):
            if thumb == 0:
                return "E"

        # F  – index curled (touches thumb), middle+ring+pinky up
        if fu == [1, 0, 1, 1, 1]:
            dist_idx_thumb = np.linalg.norm(norm[8] - norm[4])
            if dist_idx_thumb < 0.25:
                return "F"

        # G  – index pointing sideways (thumb parallel)
        if fu == [1, 1, 0, 0, 0]:
            idx_vec = norm[8] - norm[5]          # index tip - MCP
            if abs(idx_vec[0]) > abs(idx_vec[1]):  # more horizontal than vertical
                return "G"
            return "L"   # thumb+index up but vertical = L

        # H  – index + middle pointing sideways
        if fu == [0, 1, 1, 0, 0]:
            idx_vec = norm[8] - norm[5]
            if abs(idx_vec[0]) > abs(idx_vec[1]):
                return "H"

        # I  – pinky only up
        if fu == [0, 0, 0, 0, 1]:
            return "I"

        # K / P  – index + middle up, thumb between them
        if fu == [1, 1, 1, 0, 0]:
            return "K"

        # L  – thumb + index up (already handled in G branch)
        if fu == [1, 1, 0, 0, 0]:
            return "L"

        # M / N  – three or two fingers over thumb
        if fu == [0, 0, 0, 0, 0]:
            return "M"

        # O  – all fingers and thumb form a circle
        if fu == [0, 0, 0, 0, 0]:
            dist = np.linalg.norm(norm[4] - norm[8])
            if dist < 0.2:
                return "O"

        # R  – index + middle crossed
        if fu == [0, 1, 1, 0, 0]:
            cross = norm[8][0] - norm[12][0]    # index x < middle x when crossed
            if abs(cross) < 0.08:
                return "R"

        # S  – fist with thumb over fingers
        if fu == [0, 0, 0, 0, 0]:
            return "S"

        # T  – thumb between index and middle (tucked)
        if fu == [0, 0, 0, 0, 0]:
            thumb_y = pts[4][1]
            index_pip_y = pts[6][1]
            if thumb_y < index_pip_y:
                return "T"

        # U  – index + middle up together (close)
        if fu == [0, 1, 1, 0, 0]:
            lateral_dist = abs(norm[8][0] - norm[12][0])
            if lateral_dist < 0.1:
                return "U"
            return "V"

        # X  – index hooked
        if fu == [0, 0, 0, 0, 0]:
            hook = pts[8][1] - pts[7][1]     # tip lower than DIP = hooked
            if hook > 0:
                return "X"

        # Y  – thumb + pinky out
        if fu == [1, 0, 0, 0, 1]:
            return "Y"

        # Z  – index pointing, drawing Z (motion-based; static fallback = Z)
        if fu == [0, 1, 0, 0, 0]:
            return "Z"

        # --- Dynamic / word-level signs (static proxy) ------------------
        # HELLO – open palm facing camera, all up
        if fu == [1, 1, 1, 1, 1]:
            return "HELLO"

        # STOP – flat hand, fingers together, thumb tucked
        if fu == [0, 1, 1, 1, 1]:
            return "STOP"

        # NO – index + middle close together, rest down (snap open/close)
        if fu == [0, 1, 1, 0, 0]:
            return "NO"

        # YES – fist bouncing (static = fist)
        if fu == [0, 0, 0, 0, 0]:
            return "YES"

        # THANK_YOU – open hand moved outward (static = open palm)
        if fu == [1, 1, 1, 1, 1]:
            return "THANK_YOU"

        return "UNKNOWN"


# ---------------------------------------------------------------------------
# ML-based recogniser  (Random Forest)
# ---------------------------------------------------------------------------

class MLRecognizer:
    """
    Trains and uses a Random Forest classifier on 63-feature landmark vectors.
    """

    DEFAULT_MODEL_PATH = os.path.join(
        os.path.dirname(__file__), "..", "models", "gesture_model.pkl"
    )

    def __init__(self, model_path: str | None = None):
        self.model_path = model_path or self.DEFAULT_MODEL_PATH
        self.model = None
        self.label_encoder = None
        self._load_model()

    def _load_model(self):
        if os.path.exists(self.model_path):
            with open(self.model_path, "rb") as f:
                data = pickle.load(f)
            self.model = data["model"]
            self.label_encoder = data["label_encoder"]
            print(f"[MLRecognizer] Model loaded from {self.model_path}")
        else:
            print("[MLRecognizer] No saved model found — will use rule-based fallback.")

    def is_ready(self) -> bool:
        return self.model is not None

    def predict(self, raw: np.ndarray) -> tuple[str, float]:
        """
        Predict gesture from a (63,) landmark array.
        Returns (label, confidence 0-1).
        """
        if not self.is_ready():
            return "UNKNOWN", 0.0

        feat = _normalize_landmarks(raw).reshape(1, -1)
        proba = self.model.predict_proba(feat)[0]
        idx = int(np.argmax(proba))
        label = self.label_encoder.inverse_transform([idx])[0]
        return label, float(proba[idx])

    def train(self, X: np.ndarray, y: np.ndarray):
        """
        Train the Random Forest on collected data.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, 63)
            Raw landmark arrays (will be normalised internally).
        y : np.ndarray, shape (n_samples,)
            String labels (e.g. 'A', 'B', 'HELLO').
        """
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import LabelEncoder
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import classification_report

        print(f"[MLRecognizer] Training on {len(X)} samples, {len(set(y))} classes …")

        X_norm = np.array([_normalize_landmarks(x) for x in X])

        le = LabelEncoder()
        y_enc = le.fit_transform(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X_norm, y_enc, test_size=0.2, random_state=42, stratify=y_enc
        )

        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        print("\n--- Classification Report ---")
        print(classification_report(y_test, y_pred, target_names=le.classes_))

        self.model = clf
        self.label_encoder = le
        self._save_model()

    def _save_model(self):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump({"model": self.model, "label_encoder": self.label_encoder}, f)
        print(f"[MLRecognizer] Model saved → {self.model_path}")


# ---------------------------------------------------------------------------
# Unified GestureRecognizer  (public API)
# ---------------------------------------------------------------------------

class GestureRecognizer:
    """
    Unified gesture recogniser.

    Priority:
      1. ML model (if trained and loaded)
      2. Rule-based fallback

    Parameters
    ----------
    use_ml       : Use ML model when available (default True).
    ml_threshold : Min ML confidence to trust the ML prediction (default 0.6).
                   Below this, falls back to rule-based.
    model_path   : Path to saved model (.pkl).  None = default path.
    """

    def __init__(
        self,
        use_ml: bool = True,
        ml_threshold: float = 0.60,
        model_path: str | None = None,
    ):
        self.rule_engine = RuleBasedRecognizer()
        self.ml_engine = MLRecognizer(model_path=model_path)
        self.use_ml = use_ml
        self.ml_threshold = ml_threshold

        # Smoothing: keep last N predictions and return majority vote
        self._history_size = 5
        self._history: list[str] = []

    # ------------------------------------------------------------------

    def predict(self, landmark_array: np.ndarray) -> tuple[str, float]:
        """
        Predict gesture label from a (63,) MediaPipe landmark array.

        Returns
        -------
        (label, confidence)
            confidence is 0–1 for ML, 1.0 for rule-based.
        """
        if landmark_array is None or len(landmark_array) != 63:
            return "UNKNOWN", 0.0

        label, conf = "UNKNOWN", 0.0

        # Try ML first
        if self.use_ml and self.ml_engine.is_ready():
            label, conf = self.ml_engine.predict(landmark_array)
            if conf < self.ml_threshold:
                # Low confidence → fall back to rule-based
                label, conf = self.rule_engine.predict(landmark_array)

        else:
            label, conf = self.rule_engine.predict(landmark_array)

        # Temporal smoothing
        label = self._smooth(label)
        return label, conf

    def train_model(self, X: np.ndarray, y: np.ndarray):
        """Delegate training to the ML engine."""
        self.ml_engine.train(X, y)

    def is_ml_ready(self) -> bool:
        return self.ml_engine.is_ready()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _smooth(self, label: str) -> str:
        """
        Majority-vote smoothing over the last `_history_size` frames.
        Prevents flickering between similar gestures.
        """
        self._history.append(label)
        if len(self._history) > self._history_size:
            self._history.pop(0)
        # Return the most common label in recent history
        return max(set(self._history), key=self._history.count)

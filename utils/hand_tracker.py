"""
hand_tracker.py
---------------
Wraps MediaPipe Hands to detect and draw hand landmarks from a video frame.
Returns normalized (x, y, z) landmark coordinates ready for gesture recognition.
"""

import cv2
import mediapipe as mp
import numpy as np


class HandTracker:
    """Detects up to `max_hands` hands per frame and exposes their landmarks."""

    # MediaPipe landmark indices for convenience
    WRIST = 0
    THUMB_TIP = 4
    INDEX_TIP = 8
    MIDDLE_TIP = 12
    RING_TIP = 16
    PINKY_TIP = 20
    FINGERTIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
    FINGER_BASES = [2, 5, 9, 13, 17]  # MCP joints

    def __init__(
        self,
        max_hands: int = 2,
        detection_confidence: float = 0.7,
        tracking_confidence: float = 0.7,
    ):
        self._mp_hands = mp.solutions.hands
        self._mp_draw = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles

        self.hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self.results = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def find_hands(self, frame: np.ndarray, draw: bool = True) -> np.ndarray:
        """
        Process a BGR frame, detect hands, optionally draw landmarks.

        Returns the (possibly annotated) frame.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        self.results = self.hands.process(rgb)
        rgb.flags.writeable = True

        if draw and self.results.multi_hand_landmarks:
            for hand_lms in self.results.multi_hand_landmarks:
                self._mp_draw.draw_landmarks(
                    frame,
                    hand_lms,
                    self._mp_hands.HAND_CONNECTIONS,
                    self._mp_styles.get_default_hand_landmarks_style(),
                    self._mp_styles.get_default_hand_connections_style(),
                )
        return frame

    def get_landmarks(self, hand_index: int = 0) -> list[dict] | None:
        """
        Return a list of 21 landmark dicts  {id, x, y, z}  for the requested
        hand, where x/y/z are normalised to [0, 1].
        Returns None if no hand is detected at that index.
        """
        if (
            self.results is None
            or self.results.multi_hand_landmarks is None
            or hand_index >= len(self.results.multi_hand_landmarks)
        ):
            return None

        landmarks = []
        for idx, lm in enumerate(
            self.results.multi_hand_landmarks[hand_index].landmark
        ):
            landmarks.append({"id": idx, "x": lm.x, "y": lm.y, "z": lm.z})
        return landmarks

    def get_landmark_array(self, hand_index: int = 0) -> np.ndarray | None:
        """
        Return a flat numpy array of shape (63,) = 21 landmarks × (x, y, z).
        Suitable for feeding directly into a classifier.
        Returns None when no hand is detected.
        """
        lms = self.get_landmarks(hand_index)
        if lms is None:
            return None
        return np.array([[l["x"], l["y"], l["z"]] for l in lms], dtype=np.float32).flatten()

    def get_hand_count(self) -> int:
        """How many hands were detected in the last processed frame."""
        if self.results and self.results.multi_hand_landmarks:
            return len(self.results.multi_hand_landmarks)
        return 0

    def get_handedness(self, hand_index: int = 0) -> str | None:
        """
        Returns 'Left' or 'Right' for the detected hand at `hand_index`.
        Note: MediaPipe labels are from the *camera* perspective (mirrored).
        """
        if (
            self.results is None
            or self.results.multi_handedness is None
            or hand_index >= len(self.results.multi_handedness)
        ):
            return None
        return self.results.multi_handedness[hand_index].classification[0].label

    def get_bounding_box(
        self, frame: np.ndarray, hand_index: int = 0, padding: int = 20
    ) -> tuple[int, int, int, int] | None:
        """
        Returns (x, y, w, h) bounding box (pixel coords) for the hand,
        with optional padding. Returns None if no hand detected.
        """
        lms = self.get_landmarks(hand_index)
        if lms is None:
            return None

        h, w = frame.shape[:2]
        xs = [int(l["x"] * w) for l in lms]
        ys = [int(l["y"] * h) for l in lms]

        x1 = max(0, min(xs) - padding)
        y1 = max(0, min(ys) - padding)
        x2 = min(w, max(xs) + padding)
        y2 = min(h, max(ys) + padding)
        return x1, y1, x2 - x1, y2 - y1

    def fingers_up(self, hand_index: int = 0) -> list[int] | None:
        """
        Returns a list of 5 ints [thumb, index, middle, ring, pinky]
        where 1 = finger extended, 0 = finger folded.
        Returns None if no hand is detected.
        """
        lms = self.get_landmarks(hand_index)
        if lms is None:
            return None

        up = []

        # Thumb: compare tip x vs IP joint x (accounts for left/right hand)
        handedness = self.get_handedness(hand_index)
        if handedness == "Right":
            up.append(1 if lms[self.THUMB_TIP]["x"] < lms[self.THUMB_TIP - 1]["x"] else 0)
        else:
            up.append(1 if lms[self.THUMB_TIP]["x"] > lms[self.THUMB_TIP - 1]["x"] else 0)

        # Four fingers: tip y < pip y means finger is up
        for tip_id in [self.INDEX_TIP, self.MIDDLE_TIP, self.RING_TIP, self.PINKY_TIP]:
            up.append(1 if lms[tip_id]["y"] < lms[tip_id - 2]["y"] else 0)

        return up

    def close(self):
        """Release MediaPipe resources."""
        self.hands.close()

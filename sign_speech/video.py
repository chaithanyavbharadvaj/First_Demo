"""Video capture and gesture detection loop."""

from __future__ import annotations

import time
from collections import deque
from typing import Deque, Iterable, Iterator, Tuple

import cv2
import mediapipe as mp
import numpy as np

from .config import AppSettings
from .gesture_classifier import normalized_landmarks, simple_rule_based_label


class HandSignStream:
    """Manage camera frames, Mediapipe processing, and gesture smoothing."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.cap = cv2.VideoCapture(settings.camera_index)
        self.history: Deque[str] = deque(maxlen=settings.history_len)
        self.last_label_time = 0.0
        self.last_spoken: str | None = None

        self.hands = mp.solutions.hands.Hands(
            max_num_hands=1,
            min_detection_confidence=settings.min_detection_conf,
            min_tracking_confidence=settings.min_tracking_conf,
        )

    def __enter__(self) -> "HandSignStream":
        if not self.cap.isOpened():
            raise RuntimeError("Camera could not be opened")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.cap.release()
        cv2.destroyAllWindows()
        self.hands.close()

    def frames(self) -> Iterator[Tuple[np.ndarray, str, float]]:
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = self.hands.process(image)

            label = "…"
            confidence = 0.0

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                lm = normalized_landmarks(hand_landmarks, frame.shape[1], frame.shape[0])
                label = simple_rule_based_label(lm)
                self.history.append(label)
                confidence = self._smooth_confidence(label)

            yield frame, label, confidence

    def _smooth_confidence(self, label: str) -> float:
        hits = sum(1 for item in self.history if item == label)
        return hits / max(1, len(self.history))

    def render_overlay(self, frame: np.ndarray, label: str, confidence: float) -> None:
        cv2.putText(
            frame,
            f"{label} ({confidence:.2f})",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    def should_announce(self, label: str, confidence: float) -> bool:
        now = time.time()
        if confidence < self.settings.min_confidence:
            return False
        if label == "UNKNOWN":
            return False
        if label == self.last_spoken and (now - self.last_label_time) < self.settings.cooldown_seconds:
            return False
        self.last_label_time = now
        return True

    def show(self, frame: np.ndarray) -> None:
        cv2.imshow(self.settings.window_name, frame)

    def should_quit(self) -> bool:
        key = cv2.waitKey(1) & 0xFF
        return key == ord("q")


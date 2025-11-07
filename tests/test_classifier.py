"""Unit tests for the simple gesture classifier."""

from __future__ import annotations

import numpy as np

from sign_speech.gesture_classifier import simple_rule_based_label


def _make_landmarks(values):
    arr = np.zeros((21, 3))
    for idx, coords in values.items():
        arr[idx] = coords
    return arr


def test_open_palm_classified_as_hello():
    lm = np.zeros((21, 3))
    for idx in [0, 5, 9, 13, 17]:
        lm[idx] = [0.0, 0.2 + idx * 0.01, 0.0]
    for idx in [4, 8, 12, 16, 20]:
        lm[idx] = [0.0, -0.2, 0.0]
    assert simple_rule_based_label(lm) == "HELLO"


def test_fist_classified_as_yes():
    lm = np.zeros((21, 3))
    assert simple_rule_based_label(lm) == "YES"


def test_two_fingers_classified_as_peace():
    lm = np.zeros((21, 3))
    lm[0] = [0.0, 0.0, 0.0]
    lm[8] = [0.0, -0.3, 0.0]
    lm[12] = [0.1, -0.3, 0.0]
    lm[16] = [0.0, 0.1, 0.0]
    lm[20] = [0.0, 0.1, 0.0]
    assert simple_rule_based_label(lm) == "PEACE"


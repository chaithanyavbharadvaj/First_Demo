"""Rule-based gesture classifier for quick demos."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def normalized_landmarks(hand_landmarks, image_w: int, image_h: int) -> np.ndarray:
    """Normalise MediaPipe landmarks to be wrist-relative and scale-invariant."""

    xs, ys, zs = [], [], []
    for lm in hand_landmarks.landmark:
        xs.append(lm.x * image_w)
        ys.append(lm.y * image_h)
        zs.append(lm.z)

    xs_arr = np.array(xs)
    ys_arr = np.array(ys)
    zs_arr = np.array(zs)

    wrist_x, wrist_y = xs_arr[0], ys_arr[0]
    xs_arr -= wrist_x
    ys_arr -= wrist_y

    scale = np.linalg.norm([xs_arr.max() - xs_arr.min(), ys_arr.max() - ys_arr.min()]) + 1e-6
    xs_arr /= scale
    ys_arr /= scale

    return np.stack([xs_arr, ys_arr, zs_arr], axis=1)


def _finger_is_extended(lm: np.ndarray, tip: int, pip: int, mcp: int, wrist: int) -> bool:
    tip_y = lm[tip][1]
    pip_y = lm[pip][1]
    mcp_y = lm[mcp][1]
    wrist_y = lm[wrist][1]

    return (tip_y < pip_y) and (pip_y < mcp_y) and (tip_y < wrist_y - 0.02)


def count_extended_fingers(lm: np.ndarray) -> Tuple[int, Dict[str, bool]]:
    th_tip, th_ip, th_mcp = 4, 3, 2
    in_tip, in_pip, in_mcp = 8, 6, 5
    mi_tip, mi_pip, mi_mcp = 12, 10, 9
    ri_tip, ri_pip, ri_mcp = 16, 14, 13
    pi_tip, pi_pip, pi_mcp = 20, 18, 17
    wrist = 0

    thumb_extended = lm[th_tip][0] > lm[th_ip][0] if lm[5][0] < lm[17][0] else lm[th_tip][0] < lm[th_ip][0]
    idx_ext = _finger_is_extended(lm, in_tip, in_pip, in_mcp, wrist)
    mid_ext = _finger_is_extended(lm, mi_tip, mi_pip, mi_mcp, wrist)
    ring_ext = _finger_is_extended(lm, ri_tip, ri_pip, ri_mcp, wrist)
    pinky_ext = _finger_is_extended(lm, pi_tip, pi_pip, pi_mcp, wrist)

    bits = {
        "thumb": thumb_extended,
        "index": idx_ext,
        "middle": mid_ext,
        "ring": ring_ext,
        "pinky": pinky_ext,
    }

    return int(thumb_extended) + int(idx_ext) + int(mid_ext) + int(ring_ext) + int(pinky_ext), bits


def simple_rule_based_label(lm: np.ndarray) -> str:
    """Determine a label using a few simple hand-shape heuristics.

    Returns one of: HELLO, GOOD, YES, PEACE, ONE, OK, ILY, CALL_ME, ROCK,
    THREE, FOUR, UNKNOWN.
    """

    def _dist(a: int, b: int) -> float:
        dx = lm[a][0] - lm[b][0]
        dy = lm[a][1] - lm[b][1]
        return float(np.hypot(dx, dy))

    count, bits = count_extended_fingers(lm)

    # Specific patterns first (order matters)
    # OK: index tip touches thumb tip (distance small)
    if _dist(8, 4) < 0.07:
        return "OK"

    # ILY: thumb + index + pinky up; middle + ring down (ASL "I love you")
    if bits["thumb"] and bits["index"] and bits["pinky"] and not bits["middle"] and not bits["ring"]:
        return "ILY"

    # CALL_ME: thumb + pinky up, others down (🤙)
    if bits["thumb"] and bits["pinky"] and not bits["index"] and not bits["middle"] and not bits["ring"]:
        return "CALL_ME"

    # ROCK: index + pinky up, middle + ring down, thumb may vary (🤘)
    if bits["index"] and bits["pinky"] and not bits["middle"] and not bits["ring"]:
        return "ROCK"

    # THREE: index + middle + ring up, thumb + pinky down
    if bits["index"] and bits["middle"] and bits["ring"] and not bits["thumb"] and not bits["pinky"]:
        return "THREE"

    # FOUR: all fingers except thumb up
    if not bits["thumb"] and bits["index"] and bits["middle"] and bits["ring"] and bits["pinky"]:
        return "FOUR"

    # Existing basics
    if bits["thumb"] and not any([bits["index"], bits["middle"], bits["ring"], bits["pinky"]]):
        return "GOOD"

    if count == 5:
        return "HELLO"

    if count == 0:
        return "YES"

    if bits["index"] and bits["middle"] and not bits["ring"] and not bits["pinky"]:
        return "PEACE"

    if bits["index"] and not bits["middle"] and not bits["ring"] and not bits["pinky"]:
        return "ONE"

    return "UNKNOWN"


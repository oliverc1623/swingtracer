"""Which way the camera faces the golfer: face-on or down the line, from the pose at address.

Face-on, the shoulders and the stance spread across the frame; down the line they
line up with the camera, so both shrink to a fraction of the torso's length. The
score is (shoulder width + ankle width) / torso length, in image space, medianed
over the first quarter of the clip (address). Measured on real clips: face-on
1.67 and 2.01, down the line 0.14 and 0.99 (the latter filmed low and behind-left
of the hands, which opens the shoulders up), so the cut sits at 1.35.
"""

from __future__ import annotations

import numpy as np

L_SH, R_SH, L_HIP, R_HIP, L_ANK, R_ANK = 11, 12, 23, 24, 27, 28
CUT = 1.35
UNSURE = (1.1, 1.55)  # scores in here get a "check this" note


def score(pose: dict) -> float | None:
    w, h = pose["width"], pose["height"]
    lm = pose.get("lm") or []
    vals = []
    for f in lm[: max(5, len(lm) // 4)]:
        if f is None:
            continue
        a = np.array([q[:2] for q in f], float) * [w, h]
        torso = float(np.hypot(*((a[L_SH] + a[R_SH]) / 2 - (a[L_HIP] + a[R_HIP]) / 2)))
        if torso < 5:
            continue
        vals.append((abs(a[L_SH, 0] - a[R_SH, 0]) + abs(a[L_ANK, 0] - a[R_ANK, 0])) / torso)
    return float(np.median(vals)) if vals else None


def classify(pose: dict) -> tuple[str, float | None, bool]:
    """("faceon" | "dtl", score, sure). With no usable pose: ("dtl", None, False)."""
    s = score(pose)
    if s is None:
        return "dtl", None, False
    return ("faceon" if s >= CUT else "dtl"), s, not (UNSURE[0] <= s <= UNSURE[1])

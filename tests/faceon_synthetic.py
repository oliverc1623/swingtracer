"""Synthetic checks for --faceon analysis (no video needed).

Run: pytest (or python tests/faceon_synthetic.py)

Builds a pose sequence with a known swing: the pelvis shifts 4 cm away from
the target by the top and 10 cm toward it by impact, spine tilt goes 8 -> 14 deg
(away from the target), the shoulders tilt +10 deg (lead higher), and the hip
and shoulder left/right labels swap for part of the backswing (as MediaPipe's
do when the body turns). It must come back for a right-hander and for the
mirrored left-hander. (Those runs have no video, so the club-based top falls
back to the hands' top, which is what they check.)

club_top gets its own check on synthetic frames: a club turning about the
hands that slows into a pause at the top and turns around at a known frame,
a still torso, and a block moving below the hips that must be ignored.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swingtracer import faceon  # noqa: E402
from swingtracer.faceon import EAR_TO_HEEL  # noqa: E402

W, H, FPS = 720, 1280, 60.0
N, TAKEAWAY, TOP, IMPACT = 200, 40, 120, 140
MM_PER_PX = 3.0
SPAN = 500.0  # ear-to-heel px, held fixed so the height scale is exact
HEIGHT_CM = MM_PER_PX * SPAN / (10 * EAR_TO_HEEL)
PX = 10 / MM_PER_PX  # px per cm


def seg(i: float, pts: list[tuple[float, float]]) -> float:
    xs, ys = zip(*pts)
    return float(np.interp(i, xs, ys))


def truth(i: float) -> dict:
    """Ground truth for a right-hander (target toward +x)."""
    pel = seg(i, [(0, 0), (TAKEAWAY, 0), (TOP, -4), (IMPACT, 10), (N, 10)])
    tilt = seg(i, [(0, 8), (TAKEAWAY, 8), (TOP, 11), (IMPACT, 14), (N, 14)])
    return {"pelvis": pel, "tilt": tilt}


def frame_lm(i: int, mirror: bool, swap: bool) -> list:
    t = truth(i)
    px = 360 + t["pelvis"] * PX
    hip_y = 760
    th = math.radians(t["tilt"])
    msx, msy = px - math.sin(th) * 260, hip_y - math.cos(th) * 260  # leans away from target (-x)
    dy = 70 * math.tan(math.radians(10))
    lead_sh, trail_sh = (msx + 70, msy - dy), (msx - 70, msy + dy)
    lead_hip, trail_hip = (px + 40, hip_y), (px - 40, hip_y)
    head = (msx, msy - 90)
    if i < TAKEAWAY:
        wrist = (360.0, 700.0)
    elif i <= TOP:
        f = (i - TAKEAWAY) / (TOP - TAKEAWAY)
        wrist = (360 - 100 * f, 700 - 300 * f)
    elif i <= IMPACT:
        f = (i - TOP) / (IMPACT - TOP)
        wrist = (260 + 120 * f, 400 + 320 * f)
    else:
        f = min(1.0, (i - IMPACT) / 30)
        wrist = (380 + 60 * f, 720 - 400 * f)
    lm = [[0.5, 0.5, 1.0] for _ in range(33)]

    def put(k, p):
        x, y = p
        if mirror:
            x = W - x
        lm[k] = [x / W, y / H, 1.0]
    a, b = (faceon.R_HIP, faceon.L_HIP) if swap else (faceon.L_HIP, faceon.R_HIP)
    put(a, lead_hip), put(b, trail_hip)
    a, b = (faceon.R_SH, faceon.L_SH) if swap else (faceon.L_SH, faceon.R_SH)
    put(a, lead_sh), put(b, trail_sh)
    put(faceon.L_EAR, (head[0] - 15, head[1])), put(faceon.R_EAR, (head[0] + 15, head[1]))
    put(faceon.L_HEEL, (px + 60, head[1] + SPAN)), put(faceon.R_HEEL, (px - 60, head[1] + SPAN))
    put(15, wrist), put(16, wrist)
    return lm


def build(mirror: bool) -> dict:
    lms = [frame_lm(i, mirror, swap=60 <= i < 80) for i in range(N)]
    return {"width": W, "height": H, "lm": lms,
            "wrist": [l[15][:2] for l in lms], "ear": [l[7][:2] for l in lms], "heel": [l[29][:2] for l in lms]}


def check(name: str, got: float, want: float, tol: float, fails: list) -> None:
    ok = abs(got - want) <= tol
    print(f"  {'ok ' if ok else 'BAD'} {name:28} got {got:+7.2f}  want {want:+7.2f}  (tol {tol})")
    if not ok:
        fails.append(name)


def run(mirror: bool) -> list:
    label = "left-hander (mirrored)" if mirror else "right-hander"
    print(label)
    fails: list = []
    info = SimpleNamespace(fps_float=FPS)
    faceon._club_top = lambda *a, **k: None  # no video here: top from the hands
    t = faceon.analyse(info, build(mirror), impact_override=IMPACT, height_cm=HEIGHT_CM)
    check("target direction", t.target, -1.0 if mirror else 1.0, 0, fails)
    check("address (takeaway) frame", t.address, TAKEAWAY - 1, 1, fails)
    check("top frame", t.top, TOP, 0, fails)
    check("impact frame", t.impact_t, IMPACT, 0, fails)
    check("mm per px", t.mm_per_px, MM_PER_PX, 0.01, fails)
    for key, k in (("top", TOP), ("impact", IMPACT), ("mid-backswing (labels swapped)", 70)):
        tr = truth(k)
        check(f"pelvis @ {key}", t.dx("pelvis", k), tr["pelvis"], 0.3, fails)
        check(f"spine tilt @ {key}", t.spine_tilt(k), tr["tilt"], 0.5, fails)
        check(f"shoulder tilt @ {key}", t.shoulder_tilt(k), 10.0, 0.5, fails)
        check(f"hip tilt @ {key}", t.hip_tilt(k), 0.0, 0.5, fails)
        check(f"trail hip @ {key}", t.dx("trail_hip", k), tr["pelvis"], 0.3, fails)
    check("tempo ratio", t.tempo_ratio, (TOP - (TAKEAWAY - 1)) / (IMPACT - TOP), 0.11, fails)
    return fails


def run_club_top() -> list:
    """Club turning about the hands, angle a(i) = a_top - c (i - top)^2: it slows into the top,
    all but stops, and turns around at CT_TOP."""
    print("club_top (synthetic frames)")
    from swingtracer.club import (L_ANK, L_EAR, L_EL, L_FOOT, L_HEEL, L_HIP, L_IDX, L_KNEE, L_SH, L_WR,
                             NOSE, R_ANK, R_EAR, R_EL, R_FOOT, R_HEEL, R_HIP, R_IDX, R_KNEE, R_SH, R_WR)
    fails: list = []
    w, h, n, top = 720, 1280, 80, 47
    hands = np.array([330.0, 330.0])
    p = np.zeros((33, 2))
    for k, xy in {L_SH: (420, 420), R_SH: (300, 420), L_HIP: (400, 700), R_HIP: (320, 700),
                  L_KNEE: (410, 880), R_KNEE: (310, 880), L_ANK: (420, 1050), R_ANK: (300, 1050),
                  L_HEEL: (420, 1070), R_HEEL: (300, 1070), L_FOOT: (440, 1075), R_FOOT: (280, 1075),
                  L_EL: (360, 380), R_EL: (300, 360), L_WR: hands, R_WR: hands, L_IDX: hands, R_IDX: hands,
                  NOSE: (360, 330), L_EAR: (380, 320), R_EAR: (340, 320)}.items():
        p[k] = xy
    lm = np.repeat(p[None], n, axis=0)
    rng = np.random.default_rng(0)
    frames = {}
    for i in range(n):
        g = np.full((h, w), 110, np.uint8)
        g += rng.integers(0, 6, (h, w), dtype=np.uint8)  # sensor noise, well under the threshold
        cv2.rectangle(g, (300, 420), (420, 700), 200, -1)  # torso (still)
        cv2.rectangle(g, (int(150 + 6 * i), 900), (int(230 + 6 * i), 1000), 30, -1)  # moving, below hips
        # Slower into the top than out of it, so the pause isn't centred on the turnaround.
        c = 0.06 if i < top else 0.4
        a = math.radians(-10 - c * (i - top) ** 2)  # below horizontal, pointing toward +x
        tip = hands + 260 * np.array([math.cos(a), -math.sin(a)])
        cv2.line(g, tuple(int(v) for v in hands), tuple(int(v) for v in tip), 240, 3)
        cv2.circle(g, tuple(int(v) for v in tip), 9, 250, -1)
        frames[i] = g
    got, info = faceon.club_top(frames, lm, top - 20, top + 12, FPS)
    print(f"  pause f{info.get('pause')}, turnaround f{got} (true f{top})")
    check("club turnaround frame", -1 if got is None else got, top, 1, fails)
    return fails


def test_faceon_right_hander(monkeypatch):
    monkeypatch.setattr(faceon, "_club_top", lambda *a, **k: None)
    assert run(False) == []


def test_faceon_left_hander(monkeypatch):
    monkeypatch.setattr(faceon, "_club_top", lambda *a, **k: None)
    assert run(True) == []


def test_club_top():
    assert run_club_top() == []


if __name__ == "__main__":
    fails = run(False) + run(True) + run_club_top()
    print("PASS" if not fails else f"FAIL: {len(fails)} check(s): {', '.join(fails)}")
    sys.exit(1 if fails else 0)

"""Synthetic checks for the club tracker (no video needed).

Run: pytest (or python tests/club_synthetic.py)

1. Shaft detector: a dark line rotating about a moving grip over a textured
   background, plus a static distractor line (like an alignment stick). On
   sharp frames the angle must be within 2 deg and the end within 3% of the
   shaft length. Motion-blurred frames are reported, not asserted.
2. Temporal model: a backswing-then-downswing angle sequence with noisy
   candidates and a decoy per frame must come back on the true path.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swingtracer import club  # noqa: E402

W, H = 720, 1280
L = 420.0
rng = np.random.default_rng(7)


def background() -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W]
    base = np.stack([120 + 40 * np.sin(xx / 37.0), 150 + 30 * np.cos(yy / 53.0), 90 + 0 * xx], 2)
    noise = rng.normal(0, 8, (H, W, 3))
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    cv2.line(img, (500, 700), (520, 1200), (60, 120, 230), 5, cv2.LINE_AA)  # static "alignment stick"
    return cv2.GaussianBlur(img, (0, 0), 1.0)


def shaft_frame(bg: np.ndarray, grip: np.ndarray, theta: float, blur_deg: float = 0.0) -> np.ndarray:
    """Draw a shaft (dark, 4 px) and a clubhead blob; blur_deg sweeps it like a fast swing."""
    angles = [theta] if blur_deg == 0 else np.linspace(theta - blur_deg / 2, theta + blur_deg / 2, 9)
    acc = np.zeros_like(bg, np.float32)
    for a in angles:
        img = bg.copy()
        d = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
        end = grip + L * d
        cv2.line(img, tuple(int(v) for v in grip), tuple(int(v) for v in end), (25, 25, 25), 4, cv2.LINE_AA)
        cv2.circle(img, tuple(int(v) for v in end), 14, (20, 20, 20), -1, cv2.LINE_AA)
        acc += img
    return (acc / len(angles)).astype(np.uint8)


def test_detector(blur_deg: float = 6.0) -> None:
    bg = background()
    sc = club.Scorer(L, H, W)
    body = np.zeros((H, W), bool)
    errs, blur_errs = [], []
    for k in range(24):
        theta = float(rng.uniform(0, 360))
        grip = np.array([rng.uniform(250, 470), rng.uniform(450, 750)])
        d = np.array([math.cos(math.radians(theta)), math.sin(math.radians(theta))])
        end = grip + L * d
        if not (40 < end[0] < W - 40 and 40 < end[1] < H - 40):
            continue  # keep the clubhead in frame for the length check
        for blur, store in ((0.0, errs), (blur_deg, blur_errs)):
            cs = sc.candidates(shaft_frame(bg, grip, theta, blur), bg, grip, body)
            if not cs:
                store.append((np.nan, np.nan))  # nothing line-like: the time model fills the frame
                continue
            c = cs[0]
            da = abs((c.theta - theta + 180) % 360 - 180)
            dr = abs(c.r - L) / L
            store.append((da, dr))
    errs, blur_errs = np.array(errs), np.array(blur_errs)
    assert not np.isnan(errs).any(), "missed a sharp shaft"
    print(f"sharp:   n={len(errs)}  angle err max {errs[:, 0].max():.1f} deg, "
          f"length err max {100 * errs[:, 1].max():.1f}% of L")
    seen = ~np.isnan(blur_errs[:, 0])
    print(f"blurred ({blur_deg:g} deg per frame): found {seen.sum()}/{len(blur_errs)}"
          + (f", angle err median {np.median(blur_errs[seen, 0]):.1f} deg" if seen.any() else ""))
    assert errs[:, 0].max() < 2.0, "angle error on sharp frames"
    assert errs[:, 1].max() < 0.03 + 16 / L, "length error on sharp frames (allowing the clubhead's radius)"


def test_temporal() -> None:
    fps, address, top, impact = 30.0, 0, 26, 37
    t = np.arange(address, impact + 1, dtype=float)
    # Angle rises 55 -> 370 by the top (slowing into it), then falls back to 55 at impact (accelerating).
    up = 55 + 315 * np.sin(np.clip(t / top, 0, 1) * math.pi / 2)
    s = np.clip((t - top) / (impact - top), 0, 1)
    true = np.where(t <= top, up, 370 - 315 * s ** 2)
    nodes = {}
    for i in range(address + 1, impact):
        lst = []
        if i not in (12, 13, 30):  # a few frames where the shaft isn't seen at all
            lst.append(club.Node(i, true[i] + rng.normal(0, 1.5), L, 4.0))
        decoy = (true[i] + rng.uniform(60, 300)) % 360  # e.g. an arm or a leg
        lst.append(club.Node(i, decoy, L * 0.4, 3.0))
        if decoy + 360 < 55 + 480:
            lst.append(club.Node(i, decoy + 360, L * 0.4, 3.0))
        nodes[i] = lst
    start = club.Node(address, true[0], L, 0.0, kind="anchor")
    end = club.Node(impact - 0.5, true[-1], L, 0.0, kind="anchor")
    path = club._choose(nodes, start, end, list(range(address + 1, impact)), fps, True, top)
    picked = {int(n.t): n.u for n in path if n.kind == "det"}
    wrong = [i for i, u in picked.items() if abs(u - true[i]) > 6]
    print(f"temporal: picked {len(picked)} frames, {len(wrong)} wrong {wrong}")
    assert not wrong, "DP picked decoys"
    assert len(picked) >= impact - address - 1 - 3 - 2, "DP skipped too many good frames"


if __name__ == "__main__":
    test_detector()
    test_temporal()
    print("ok")

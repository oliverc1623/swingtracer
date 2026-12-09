"""Club shaft + clubhead tracking and a down-the-line swing-plane check (--club).

Pipeline (all in pose/analysis space, 720 px wide):

1. Per frame, score straight lines that start near the grip (wrists + index
   knuckles from the pose model). A line scores where the image has a thin
   ridge (the shaft: dark on sky, bright on trees) across it, on pixels that
   differ from the clip's median background (so the static alignment stick,
   fence posts and mat edges never count), and off the golfer's body (a mask
   drawn from the pose skeleton, so legs and arms don't count). Each line's
   score is its best prefix sum of (ridge - tau): long, continuous evidence
   wins, and the prefix's end is where the shaft stops (the clubhead).
2. Over time, the club angle (grip -> clubhead, image coordinates, unwrapped)
   rises through the backswing and falls through the downswing. A dynamic
   programme picks one candidate per frame (or skips the frame) under that
   up-then-down rule with per-frame step limits, pinned to the address shaft
   and to the clubhead being at the ball at impact.
3. Gaps are filled with a monotone cubic (PCHIP) through the chosen frames.
   Frames that weren't seen directly are flagged "estimated".

Plane geometry is 2D, as in down-the-line video apps:
  - shaft plane: the address shaft line, extended
  - shoulder plane: ball -> trail shoulder at address
The clubhead should travel between them in the downswing: below the shaft
plane line is "under" (shallow / stuck), above the shoulder line is "over"
(steep / over the top).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import video
from .trajectory import pchip

# MediaPipe landmark indices.
NOSE, L_EAR, R_EAR = 0, 7, 8
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_IDX, R_IDX = 19, 20
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 23, 24, 25, 26, 27, 28
L_HEEL, R_HEEL, L_FOOT, R_FOOT = 29, 30, 31, 32

TAU = 1.0  # ridge strength (grey levels / px^2) a sample must beat to extend a line
FG_THRESH = 25  # |frame - background| (any channel) that counts as "something moved here"
N_CAND = 4  # candidate lines kept per frame
ACCEL_PEN = 2.0  # DP cost of a change in turning speed equal to the phase's max speed
CACHE_VERSION = 1


# ------------------------------------------------------------------ pose helpers

def landmarks(pose: dict) -> np.ndarray:
    """(n, 33, 2) landmark positions in pose px, gaps interpolated over time."""
    w, h = pose["width"], pose["height"]
    lm = pose.get("lm")
    if not lm:
        raise RuntimeError("pose cache has no full landmarks; delete SWING.pose.json and rerun")
    n = len(lm)
    out = np.full((n, 33, 2), np.nan)
    for i, p in enumerate(lm):
        if p is not None:
            out[i] = np.array([q[:2] for q in p]) * [w, h]
    ok = ~np.isnan(out[:, 0, 0])
    if not ok.any():
        raise RuntimeError("pose model found no person in the clip")
    idx = np.arange(n)
    for k in range(33):
        for c in range(2):
            out[:, k, c] = np.interp(idx, idx[ok], out[ok, k, c])
    return out


def grip_points(lm: np.ndarray) -> np.ndarray:
    """Where the shaft starts: mean of both wrists and index knuckles."""
    return lm[:, [L_WR, R_WR, L_IDX, R_IDX]].mean(axis=1)


def body_mask(p: np.ndarray, h: int, w: int) -> np.ndarray:
    """Golfer's legs, torso, upper arms/forearms and head, drawn from one frame's landmarks."""
    m = np.zeros((h, w), np.uint8)
    T = max(10.0, float(np.hypot(*((p[L_SH] + p[R_SH]) / 2 - (p[L_HIP] + p[R_HIP]) / 2))))
    P = lambda k: tuple(int(v) for v in np.round(p[k]))  # noqa: E731
    limbs = [(L_HIP, L_KNEE, .38), (R_HIP, R_KNEE, .38), (L_KNEE, L_ANK, .28), (R_KNEE, R_ANK, .28),
             (L_ANK, L_FOOT, .2), (R_ANK, R_FOOT, .2), (L_HEEL, L_FOOT, .2), (R_HEEL, R_FOOT, .2),
             (L_SH, L_EL, .26), (R_SH, R_EL, .26), (L_EL, L_WR, .24), (R_EL, R_WR, .24)]
    for a, b, k in limbs:
        cv2.line(m, P(a), P(b), 255, max(1, int(k * T)))
    torso = np.round(p[[L_SH, R_SH, R_HIP, L_HIP]]).astype(np.int32)
    cv2.fillConvexPoly(m, cv2.convexHull(torso), 255)
    head = np.round(p[[NOSE, L_EAR, R_EAR]].mean(0)).astype(int)
    cv2.circle(m, tuple(int(v) for v in head), int(.36 * T), 255, -1)
    for k in (L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE):
        cv2.circle(m, P(k), int(.2 * T), 255, -1)
    return m > 0


# ------------------------------------------------------------------ per-frame detection

@dataclass
class Cand:
    theta: float  # deg, image coords (x right, y down), direction grip -> clubhead
    off: float  # px, perpendicular offset of the line from the grip point
    r: float  # px from the grip (along the line) to where the shaft evidence ends
    score: float
    clipped: bool  # line ran out of the frame before the evidence ended


class Scorer:
    def __init__(self, L: float, h: int, w: int):
        self.L, self.h, self.w = L, h, w
        self.ths = np.deg2rad(np.arange(0, 360, 1.0))
        self.rs = np.arange(0.22 * L, 1.6 * L, max(1.0, L / 250))
        half = 0.05 * L
        self.offs = np.linspace(-half, half, 2 * max(2, round(half / 3)) + 1)
        D = np.stack([np.cos(self.ths), np.sin(self.ths)], 1)
        self.D, self.N = D, np.stack([-D[:, 1], D[:, 0]], 1)
        # Sample grid relative to the grip: (T, O, R, 2)
        self.rel = (self.offs[None, :, None, None] * self.N[:, None, None, :]
                    + self.rs[None, None, :, None] * self.D[:, None, None, :]).astype(np.float32)

    def candidates(self, frame: np.ndarray, bg: np.ndarray, grip: np.ndarray, body: np.ndarray,
                   ground_y: int | None = None) -> list[Cand]:
        h, w = self.h, self.w
        g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.8)
        Ix = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8
        Iy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8
        Ixx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3) / 4
        Iyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3) / 4
        Ixy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3) / 4
        fg = foreground(frame, bg, ground_y)

        P = self.rel + grip.astype(np.float32)
        x = np.rint(P[..., 0]).astype(np.int32)
        y = np.rint(P[..., 1]).astype(np.int32)
        inb = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        xc, yc = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
        n0, n1 = self.N[:, None, None, 0], self.N[:, None, None, 1]
        a, b, c = Ixx[yc, xc], Ixy[yc, xc], Iyy[yc, xc]
        Inn = a * n0 * n0 + 2 * b * n0 * n1 + c * n1 * n1  # curvature across the line
        Itt = a * n1 * n1 - 2 * b * n0 * n1 + c * n0 * n0  # curvature along it (blobs, corners)
        In = Ix[yc, xc] * n0 + Iy[yc, xc] * n1  # slope across it (step edges, not thin lines)
        ridge = np.clip(np.abs(Inn) - np.abs(Itt) - 0.5 * np.abs(In), 0, None) * fg[yc, xc]
        valid = inb & ~body[yc, xc]
        cs = np.cumsum(np.where(valid, ridge - TAU, 0.0), axis=2)
        end = cs.argmax(2)
        S = cs.max(2)  # (T, O)
        o = S.argmax(1)
        s = S[np.arange(len(self.ths)), o]

        out: list[Cand] = []
        for j in np.argsort(-s):
            if s[j] <= 0 or len(out) == N_CAND:
                break
            th = float(np.rad2deg(self.ths[j]))
            if any(min(abs(th - c.theta), 360 - abs(th - c.theta)) < 8 for c in out):
                continue
            r, clipped = self._extend(fg, body, grip, j, float(self.offs[o[j]]), float(self.rs[end[j, o[j]]]))
            out.append(Cand(th, float(self.offs[o[j]]), r, float(s[j]), clipped))
        return out

    def _extend(self, fg: np.ndarray, body: np.ndarray, grip: np.ndarray, j: int, off: float,
                r0: float) -> tuple[float, bool]:
        """Follow moving pixels past the ridge's end to the clubhead.

        Over the dark mat, and when blurred, the shaft's ridge is weak, so the
        ridge score stops early; the shaft and clubhead still differ from the
        background there. A blurred shaft can fade out entirely before the
        clubhead, so after the continuous run ends, a solid run of moving pixels
        a little further along the same line (the clubhead) is taken too.
        Returns (end distance from the grip, whether the line left the frame first).
        """
        h, w = self.h, self.w
        d, nrm = self.D[j], self.N[j]
        rr = np.arange(r0, 1.7 * self.L, 1.0)
        if not len(rr):
            return r0, False
        half = max(2.0, 0.012 * self.L)
        es = np.linspace(-half, half, 5)
        P = grip + off * nrm + rr[:, None, None] * d + es[None, :, None] * nrm  # (R, E, 2)
        x = np.rint(P[..., 0]).astype(int)
        y = np.rint(P[..., 1]).astype(int)
        inb = ((x >= 0) & (x < w) & (y >= 0) & (y < h)).all(1)
        out_at = int(np.argmin(inb)) if not inb.all() else len(rr)
        xc, yc = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
        masked = body[yc, xc].any(1)
        hit = fg[yc, xc].any(1) & ~masked
        n = out_at

        def run_end(k0: int, gap_max: int) -> int:
            last, gap = k0, 0
            for k in range(k0, n):
                if hit[k] or masked[k]:
                    last = k if hit[k] else last
                    gap = 0
                else:
                    gap += 1
                    if gap > gap_max:
                        break
            return last

        last = run_end(0, max(3, int(0.06 * self.L)))
        # A solid blob (the clubhead) further along the line?
        min_len, look = max(4, int(0.04 * self.L)), int(0.8 * self.L)
        k, stop = last + 1, min(n, last + look)
        while k < stop:
            if hit[k]:
                e = k
                while e + 1 < n and (hit[e + 1] or (e + 2 < n and hit[e + 2])):
                    e += 1
                if e - k + 1 >= min_len:
                    last = run_end(e, max(3, int(0.06 * self.L)))
                    break
                k = e + 1
            else:
                k += 1
        clipped = out_at < len(rr) and n - 1 - last <= max(3, int(0.06 * self.L))
        return float(rr[last]), bool(clipped)


def foreground(frame: np.ndarray, bg: np.ndarray, ground_y: int | None = None) -> np.ndarray:
    """Pixels that differ from the background, minus moving shadows on the ground.

    In sun the club's and golfer's shadows sweep across the mat, and the median
    background has the golfer's address shadow baked in, so the ground both
    darkens and brightens. Either way all channels change by about the same
    factor (blue a little less: shadows are lit by the sky). Only rows below
    ground_y (the feet) are tested, since a black shaft can look like a deep shadow;
    None skips the shadow test.
    """
    fg = cv2.absdiff(frame, bg).max(2) > FG_THRESH
    if ground_y is None or ground_y >= frame.shape[0]:
        return fg
    f = frame[ground_y:].astype(np.float32)
    g = bg[ground_y:].astype(np.float32)
    lb, lg, lr = np.moveaxis(np.log((f + 4) / (g + 4)), 2, 0)
    mag = np.abs(lg)
    shadow = ((lb * lg > 0) & (lr * lg > 0) & (mag > 0.15)
              & (np.abs(lr - lg) < 0.35 * mag + 0.05)
              & (np.abs(lb) < 1.2 * mag + 0.05) & (np.abs(lb) > 0.25 * mag))
    fg[ground_y:] &= ~shadow
    return fg


def background(info: video.VideoInfo, width: int, samples: int = 31) -> np.ndarray:
    n = info.nb_frames or max(1, round(info.duration * info.fps_float))
    stride = max(1, n // samples)
    frames = list(video.read_frames(info, width, stride=stride))
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


# ------------------------------------------------------------------ temporal model

@dataclass
class Node:
    t: float  # frame (fractional for the impact anchor)
    u: float  # unwrapped angle, deg
    r: float
    reward: float
    clipped: bool = False
    kind: str = "det"  # det | anchor | user


def _choose(nodes_by_frame: dict[int, list[Node]], start: Node, end: Node | None, frames: list[int],
            fps: float, up_allowed: bool, top: int) -> list[Node]:
    """Best path start -> (end) through at most one node per frame.

    Angle may only rise (backswing) then fall (downswing); once falling it can't
    rise again, and the turn can only happen near the top found from the hands.
    Each step is bounded by how fast a club turns at that phase: it's slow
    through the top, quicker in the backswing, and fastest in the downswing.
    """
    q = 30.0 / fps  # 30 fps frames per frame of this clip
    tol = 6.0
    # The club keeps turning back for a moment after the hands start down, so it changes
    # direction at or just after the top found from the hands.
    t_a, t_b = top - 0.07 * fps, top + 0.25 * fps

    def vmax(t: float) -> float:  # deg per 30 fps frame
        return 30.0 if t_a <= t <= t_b else 55.0 if t < t_a else 120.0

    gap_max = max(2, round(0.4 * fps))
    skip_pen = 0.6 * q

    seq = [start] + [nd for f in frames for nd in nodes_by_frame.get(f, [])] + ([end] if end else [])
    # state: (node index, phase) with phase 0 = rising, 1 = falling -> (score, previous state,
    # angular speed arriving here). Penalising changes of speed (relative to how fast the club
    # can turn in that phase) is an approximation of a second-order DP: it keeps a few
    # look-alike lines (an arm, a shirt edge) from pulling the path off and back.
    best = {(0, 0 if up_allowed else 1): (start.reward, None, 0.0)}
    for j in range(1, len(seq)):
        b = seq[j]
        for i in range(j - 1, -1, -1):
            a = seq[i]
            dt = b.t - a.t
            if dt <= 0:
                continue
            if dt > gap_max:
                break
            k = dt * q
            du = b.u - a.u
            v = du / k
            vm = max(vmax(a.t), vmax(b.t))
            lim = vm * k + tol
            for pa in (0, 1):
                if (i, pa) not in best:
                    continue
                prev_score, _, v_in = best[(i, pa)]
                base = (prev_score + b.reward - skip_pen * max(0.0, dt - 1)
                        - ACCEL_PEN * abs(v - v_in) / vm * (1 if a.kind != "anchor" else 0))
                for pb in ((0, 1) if pa == 0 else (1,)):
                    if pb == 0 and not up_allowed:
                        continue
                    if pb == 1 and pa == 0 and not (t_a <= b.t <= t_b or b.kind == "anchor"):
                        continue
                    if pb == 0 and not (-tol <= du <= lim):
                        continue
                    if pb == 1 and not (-lim <= du <= tol):
                        continue
                    if (j, pb) not in best or base > best[(j, pb)][0]:
                        best[(j, pb)] = (base, (i, pa), v)
    if end is not None:
        key = (len(seq) - 1, 1)
        if key not in best:
            raise RuntimeError("couldn't follow the club from address to impact")
    else:
        key = max(best, key=lambda s: best[s][0])
    path = []
    while key is not None:
        path.append(seq[key[0]])
        key = best[key][1]
    return path[::-1]


def _unwrap_opts(theta: float, ref: float, lo: float, hi: float) -> list[float]:
    out = []
    for k in range(-2, 3):
        u = theta + 360 * k
        if ref + lo <= u <= ref + hi:
            out.append(u)
    return out


# ------------------------------------------------------------------ result

@dataclass
class ClubTrack:
    w: int
    h: int
    fps: float
    first: int  # first tracked frame (address)
    grip: np.ndarray  # (m, 2) per tracked frame, analysis px
    head: np.ndarray  # (m, 2) clubhead (end of the shaft), analysis px
    u: np.ndarray  # (m,) unwrapped shaft angle, deg
    r: np.ndarray  # (m,) projected shaft length, px
    flag: list[str]  # "measured" | "estimated" | "user"
    L: float  # shaft length at address, px
    ball: np.ndarray  # (2,)
    toward: float  # +1 if the ball is to the right of the golfer (right-handed, DTL)
    address: int
    top: int
    impact: int
    impact_t: float
    shoulder: np.ndarray  # trail shoulder at address
    mm_per_px: float | None
    strike: np.ndarray | None = None  # clubhead at the moment of impact (impact_t), at the ball
    checkpoints: dict[str, int] = field(default_factory=dict)
    lm: np.ndarray | None = None  # (n, 33, 2), not cached

    @property
    def last(self) -> int:
        return self.first + len(self.u) - 1

    def has(self, i: int) -> bool:
        return self.first <= i <= self.last

    def at(self, i: int) -> int:
        return min(max(i - self.first, 0), len(self.u) - 1)

    def head_at(self, t: float) -> np.ndarray:
        """Clubhead at fractional frame t (straight-line between frames)."""
        a = self.at(int(math.floor(t)))
        b = self.at(int(math.floor(t)) + 1)
        f = t - math.floor(t)
        return self.head[a] * (1 - f) + self.head[b] * f

    # --- plane geometry (golfer frame: x' = toward * (x - ball_x), golfer at x' < 0)
    def gf(self, p) -> np.ndarray:
        p = np.asarray(p, float)
        return np.stack([self.toward * (p[..., 0] - self.ball[0]), p[..., 1] - self.ball[1]], -1)

    @property
    def shaft_plane(self) -> tuple[np.ndarray, np.ndarray]:
        """(point on line, unit direction pointing up toward the golfer) in analysis px."""
        a, g = self.head[0], self.grip[0]
        d = g - a
        return a, d / np.hypot(*d)

    @property
    def shoulder_plane(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.shoulder - self.ball
        return self.ball.copy(), d / np.hypot(*d)

    def side(self, p, line) -> float:
        """Signed px from the line: + is above / ball side ("over"), - is below / golfer side ("under")."""
        o, d = line
        o2, d2 = self.gf(o), np.array([self.toward * d[0], d[1]])
        v = self.gf(p) - o2
        return float(d2[0] * v[1] - d2[1] * v[0])

    def cm(self, px: float) -> float | None:
        return px * self.mm_per_px / 10 if self.mm_per_px else None

    def zone(self, p) -> tuple[str, float]:
        """('in' | 'under' | 'over', px outside the zone) for a clubhead position."""
        lo = self.side(p, self.shaft_plane)
        hi = self.side(p, self.shoulder_plane)
        if self.side(self.shoulder, self.shaft_plane) < 0:  # lines swapped (odd camera angle)
            lo, hi = hi, lo
        if lo < 0:
            return "under", -lo
        if hi > 0:
            return "over", hi
        return "in", 0.0

    def incline(self, i: int) -> float:
        """Shaft line's angle above horizontal, rising toward the golfer (deg, 0..180; 90 = vertical)."""
        k = self.at(i)
        d = self.gf(self.grip[k]) - self.gf(self.head[k])
        if d[1] > 0:
            d = -d
        return float(np.degrees(np.arctan2(-d[1], -d[0])) % 180)

    @property
    def plane_incline(self) -> float:
        d = self.gf(self.grip[0]) - self.gf(self.head[0])
        return float(np.degrees(np.arctan2(-d[1], -d[0])) % 180)

    def metrics(self, i: int) -> dict:
        k = self.at(i)
        g, hd = self.grip[k], self.head[k]
        dev = (self.incline(i) - self.plane_incline + 90) % 180 - 90
        G, Hh = self.gf(g), self.gf(hd)
        dy = G[1] - Hh[1]
        aim = None
        if abs(dy) > 1e-3:
            x_at_ball_row = G[0] + (0 - G[1]) * (G[0] - Hh[0]) / dy
            aim = x_at_ball_row  # + = beyond the ball (outside), - = inside, px
        zone, out = self.zone(hd)
        return {
            "frame": i,
            "flag": self.flag[k],
            "angle_vs_plane": dev,  # + steeper than the address shaft, - flatter
            "foreshortened": self.r[k] < 0.45 * self.L,
            # Where the shaft line, extended, meets the ball's row (at the ball's distance, so cm hold).
            "aim_cm": self.cm(aim) if aim is not None and abs(aim) < 1.2 * self.L else None,
            # Where the clubhead is across the frame relative to the hands. Only words: the clubhead
            # is often much nearer the camera than the ball, so a cm figure would be inflated.
            "head_vs_hands": ("over the" if abs(Hh[0] - G[0]) < 0.1 * self.L
                              else "outside the" if Hh[0] > G[0] else "inside the"),
            "zone": zone,
            "zone_out_cm": self.cm(out),
        }

    # --- cache
    def to_json(self) -> dict:
        W, H = self.w, self.h
        fr = lambda p: [round(float(p[0]) / W, 5), round(float(p[1]) / H, 5)]  # noqa: E731
        return {
            "version": CACHE_VERSION, "width": W, "height": H, "fps": self.fps, "first": self.first,
            "grip": [fr(p) for p in self.grip], "head": [fr(p) for p in self.head],
            "u": [round(float(v), 2) for v in self.u], "r": [round(float(v) / W, 5) for v in self.r],
            "flag": self.flag, "L": self.L / W, "ball": fr(self.ball), "toward": self.toward,
            "address": self.address, "top": self.top, "impact": self.impact, "impact_t": self.impact_t,
            "shoulder": fr(self.shoulder), "mm_per_px": self.mm_per_px, "checkpoints": self.checkpoints,
            "strike": fr(self.strike) if self.strike is not None else None,
        }

    @classmethod
    def from_json(cls, d: dict) -> "ClubTrack":
        W, H = d["width"], d["height"]
        px = lambda a: np.array(a, float) * [W, H]  # noqa: E731
        return cls(w=W, h=H, fps=d["fps"], first=d["first"], grip=px(d["grip"]), head=px(d["head"]),
                   u=np.array(d["u"], float), r=np.array(d["r"], float) * W, flag=list(d["flag"]),
                   L=d["L"] * W, ball=px(d["ball"]), toward=d["toward"], address=d["address"], top=d["top"],
                   impact=d["impact"], impact_t=d["impact_t"], shoulder=px(d["shoulder"]),
                   mm_per_px=d["mm_per_px"], checkpoints=d.get("checkpoints", {}),
                   strike=px(d["strike"]) if d.get("strike") else None)


# ------------------------------------------------------------------ main entry

def _cross(y: np.ndarray, level: np.ndarray, start: int, stop: int, upward: bool) -> int | None:
    """First frame in [start, stop) where y crosses `level` (upward: from below it to above it, image y down)."""
    for i in range(max(start, 1), min(stop, len(y))):
        before, now = y[i - 1] - level[i - 1], y[i] - level[i]
        if upward and before > 0 >= now:
            return i
        if not upward and before < 0 <= now:
            return i
    return None


def checkpoints(lm: np.ndarray, ct: "ClubTrack") -> dict[str, int]:
    """Standard down-the-line positions.

    P2 / P6: shaft parallel to the ground, i.e. clubhead level with the hands
    (from a camera near hand height a level shaft looks level).
    P3 / P5: lead arm parallel to the ground: lead wrist level with the lead shoulder.
    """
    lead_sh, lead_wr = (L_SH, L_WR) if ct.toward > 0 else (R_SH, R_WR)
    a, top, imp = ct.address, ct.top, ct.impact
    out = {"address": a, "top": top, "impact": imp}
    idx = np.arange(ct.first, ct.last + 1)
    head_y = np.full(len(lm), np.nan)
    grip_y = np.full(len(lm), np.nan)
    head_y[idx], grip_y[idx] = ct.head[:, 1], ct.grip[:, 1]

    def nearest(cross: int | None, y, level) -> int | None:
        if cross is None:
            return None
        return cross if abs(y[cross] - level[cross]) <= abs(y[cross - 1] - level[cross - 1]) else cross - 1

    wy, sy = lm[:, lead_wr, 1], lm[:, lead_sh, 1]
    p3 = nearest(_cross(wy, sy, a, top + 1, True), wy, sy)
    p2 = nearest(_cross(head_y, grip_y, a, (p3 or top) + 1, True), head_y, grip_y)
    p5 = nearest(_cross(wy, sy, top, imp, False), wy, sy)
    # The shaft is roughly level at the top too, so look for P6 only once the hands are coming down.
    p6 = nearest(_cross(head_y, grip_y, p5 if p5 is not None else top + 1, imp, False), head_y, grip_y)
    for name, k in (("P2", p2), ("P3", p3), ("P5", p5), ("P6", p6)):
        if k is not None:
            out[name] = int(k)
    return out


def track(info: video.VideoInfo, pose: dict, ball_frac: tuple[float, float], address: int, top: int,
          impact: int, impact_t: float, toward: float, mm_per_px: float | None,
          overrides: dict[int, tuple[float, float]] | None = None, debug_dir: Path | None = None,
          log=print) -> ClubTrack:
    """Track the club from address to shortly after impact.

    ball_frac: ball at address as a fraction of the frame. impact: first frame
    with the ball gone; impact_t: when the strike happened (fractional frame).
    overrides: {frame: clubhead (fraction of frame)} clicked by the user.
    """
    W, H = pose["width"], pose["height"]
    fps = info.fps_float
    lm = landmarks(pose)
    n = len(lm)
    grip = grip_points(lm)
    ball = np.array(ball_frac) * [W, H]
    overrides = overrides or {}

    # Address shaft: the clubhead sits just behind the ball.
    L = float(np.hypot(*(ball - grip[address])))
    if L < 0.1 * W:
        raise RuntimeError("grip and ball are implausibly close at address; check the ball position")
    # Both hands hold the club, so wrists far apart means the pose model is guessing
    # (typically the hands have left the frame at the top). Don't look for the shaft from
    # such a grip point; interpolate the grip across those frames instead.
    spread = np.hypot(*(lm[:, L_WR] - lm[:, R_WR]).T)
    grip_ok = spread <= 0.2 * L
    grip_ok[address] = True
    if (~grip_ok).any():
        idx = np.arange(n)
        for c in range(2):
            grip[:, c] = np.interp(idx, idx[grip_ok], grip[grip_ok, c])
    last = min(n - 1, impact)

    bg = background(info, W)
    ground_y = int(lm[address, [L_HEEL, R_HEEL], 1].mean())  # shadows only get tested below the feet
    scorer = Scorer(L, H, W)
    cands: dict[int, list[Cand]] = {}
    for i, f in enumerate(video.read_frames(info, W)):
        if i > last:
            break
        if i < address:
            continue
        if f.shape[:2] != (H, W):
            raise RuntimeError("pose and video sizes differ; delete SWING.pose.json and rerun")
        cands[i] = scorer.candidates(f, bg, grip[i], body_mask(lm[i], H, W), ground_y)
        if debug_dir is not None:
            _debug_frame(debug_dir, i, f, grip[i], cands[i], body_mask(lm[i], H, W))

    # Address angle: the candidate pointing at the ball, refined from the image.
    th_ball = math.degrees(math.atan2(*(ball - grip[address])[::-1])) % 360
    best = [c for c in cands[address] if min(abs(c.theta - th_ball), 360 - abs(c.theta - th_ball)) < 10]
    if best:
        c0 = max(best, key=lambda c: c.score)
        th_addr, r_addr = c0.theta, float(np.clip(c0.r, 0.8 * L, 1.4 * L))
    else:
        th_addr, r_addr = th_ball, L
        log("  note: shaft at address not found in the image; using grip -> ball")
    L = r_addr
    u_addr = th_addr

    # The clubhead returns to the ball at impact (offset like at address).
    head_addr = grip[address] + r_addr * np.array([math.cos(math.radians(th_addr)), math.sin(math.radians(th_addr))])
    g_imp = _lerp(grip, impact_t)
    # At the strike the clubhead is at the ball. It sits behind the ball at address (toward a
    # down-the-line camera, so lower in the frame); keep only its sideways offset.
    head_at_impact = np.array([head_addr[0], ball[1]])
    v = head_at_impact - g_imp
    th_imp = math.degrees(math.atan2(v[1], v[0])) % 360
    r_imp = float(np.hypot(*v))
    u_imp = min(_unwrap_opts(th_imp, u_addr, -90, 90), key=lambda u: abs(u - u_addr))

    def reward(c: Cand, i: int) -> float:
        rw = (math.sqrt(c.score) - 4.0) * 30.0 / fps
        # A line from the grip along a forearm is the arm's edge, not the shaft.
        for el in (L_EL, R_EL):
            v = lm[i, el] - grip[i]
            a = math.degrees(math.atan2(v[1], v[0])) % 360
            if min(abs(a - c.theta), 360 - abs(a - c.theta)) < 15:
                rw = min(rw, -1.0)
        # From down the line the clubhead is never seen over the golfer's torso before impact;
        # a line ending there is a shirt crease or an arm.
        th = math.radians(c.theta)
        end = grip[i] + c.r * np.array([math.cos(th), math.sin(th)])
        torso = lm[i, [L_SH, R_SH, R_HIP, L_HIP]].astype(np.float32)
        T = float(np.hypot(*(torso[:2].mean(0) - torso[2:].mean(0))))
        # Landmarks are joints; the shirt reaches a bit past them.
        if cv2.pointPolygonTest(cv2.convexHull(torso), (float(end[0]), float(end[1])), True) > -0.15 * T:
            rw = min(rw, -1.0)
        return rw

    nodes: dict[int, list[Node]] = {}
    for i, cs in cands.items():
        if i == address or (not grip_ok[i] and i not in overrides):
            continue
        if i in overrides:
            p = np.array(overrides[i]) * [W, H] - grip[i]
            th = math.degrees(math.atan2(p[1], p[0])) % 360
            lo, hi = (-30, 480) if i <= impact else (-480, 90)
            nodes[i] = [Node(i, u, float(np.hypot(*p)), 1e3, False, "user") for u in _unwrap_opts(th, u_addr, lo, hi)]
            continue
        lst = []
        for c in cs:
            lo, hi = (-30, 480) if i <= impact else (-480, 90)
            for u in _unwrap_opts(c.theta, u_addr, lo, hi):
                lst.append(Node(i, u, c.r, reward(c, i), c.clipped))
        nodes[i] = lst

    start = Node(address, u_addr, r_addr, 0.0, False, "anchor")
    end = Node(impact_t, u_imp, r_imp, 0.0, False, "anchor")
    pre = [f for f in range(address + 1, impact + 1) if f < impact_t]
    path = _choose(nodes, start, end, pre, fps, up_allowed=True, top=top)

    # Fill every frame: monotone cubic through the chosen angles and lengths.
    frames = np.arange(address, int(path[-1].t) + 1)
    pt = np.array([nd.t for nd in path])
    pu = np.array([nd.u for nd in path])
    u = pchip(pt, pu, frames.astype(float))
    # Shaft length is the noisiest measurement (where the shaft fades into the mat or blur), so
    # take a running median of 3 over the measured lengths before interpolating.
    good_r = [nd for nd in path if not nd.clipped]
    rt = np.array([nd.t for nd in good_r])
    rv = np.array([nd.r for nd in good_r])
    if len(rv) >= 3:
        med = rv.copy()
        med[1:-1] = np.median(np.stack([rv[:-2], rv[1:-1], rv[2:]]), axis=0)
        keep = np.array([nd.kind != "det" for nd in good_r])  # anchors and clicks stay exact
        rv = np.where(keep, rv, med)
    r = pchip(rt, rv, frames.astype(float))
    seen = {int(nd.t): nd for nd in path if nd.kind in ("det", "user") and float(nd.t).is_integer()}
    for f, nd in seen.items():
        if nd.clipped:
            r[f - address] = max(r[f - address], nd.r)
    r = np.clip(r, 0.12 * L, 1.7 * L)
    flags = []
    for f in frames:
        nd = seen.get(int(f))
        flags.append("user" if nd and nd.kind == "user" else "measured" if nd else "estimated")
    flags[0] = "measured"

    g = grip[frames]
    ang = np.radians(u)
    head = g + r[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)
    # The backswing is slow enough (a few px per frame) that frame-to-frame wobble in the
    # measured length is noise: smooth it with a small 1-2-1 kernel. The downswing isn't.
    k_top = min(top - address, len(head) - 1)
    for _ in range(2):
        if k_top >= 2:
            head[1:k_top] = 0.25 * head[:k_top - 1] + 0.5 * head[1:k_top] + 0.25 * head[2:k_top + 1]
    trail = R_SH if toward > 0 else L_SH  # right-handed: right shoulder is the trail one
    ct = ClubTrack(w=W, h=H, fps=fps, first=address, grip=g, head=head, u=u, r=r, flag=flags, L=L, ball=ball,
                   toward=toward, address=address, top=top, impact=impact, impact_t=impact_t,
                   shoulder=lm[address, trail].copy(), mm_per_px=mm_per_px, strike=head_at_impact)
    ct.checkpoints = checkpoints(lm, ct)
    ct.lm = lm
    n_seen = sum(1 for f in flags if f != "estimated")
    log(f"club: tracked f{address}-f{frames[-1]}, shaft seen in {n_seen}/{len(flags)} frames, "
        f"length at address {L:.0f} px")
    return ct


def _lerp(a: np.ndarray, t: float) -> np.ndarray:
    i = int(math.floor(t))
    i = min(max(i, 0), len(a) - 1)
    j = min(i + 1, len(a) - 1)
    f = t - math.floor(t)
    return a[i] * (1 - f) + a[j] * f


def _debug_frame(d: Path, i: int, f: np.ndarray, grip: np.ndarray, cands: list[Cand], body: np.ndarray) -> None:
    img = f.copy()
    img[body] = (img[body] * 0.55).astype(np.uint8)
    cols = [(0, 0, 255), (0, 255, 255), (255, 0, 0), (255, 0, 255)]
    for c, col in zip(cands, cols):
        dvec = np.array([math.cos(math.radians(c.theta)), math.sin(math.radians(c.theta))])
        nvec = np.array([-dvec[1], dvec[0]])
        p0 = grip + c.off * nvec
        p1 = p0 + c.r * dvec
        cv2.line(img, tuple(int(v) for v in p0), tuple(int(v) for v in p1), col, 2, cv2.LINE_AA)
        cv2.putText(img, f"{c.theta:.0f} {c.score:.0f}", tuple(int(v) for v in p1 + 4), 0, 0.5, col, 1)
    cv2.circle(img, tuple(int(v) for v in grip), 5, (255, 0, 255), -1)
    cv2.putText(img, str(i), (10, 40), 0, 1.2, (0, 0, 255), 3)
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / f"cand_{i:04d}.jpg"), img)


# ------------------------------------------------------------------ cache I/O

def cache_path(src: Path) -> Path:
    return src.with_name(src.stem + ".club.json")


def save(src: Path, ct: ClubTrack, overrides: dict[int, tuple[float, float]]) -> None:
    d = ct.to_json()
    d["overrides"] = {str(k): list(v) for k, v in overrides.items()}
    cache_path(src).write_text(json.dumps(d, separators=(",", ":")))


def load(src: Path) -> tuple[ClubTrack | None, dict[int, tuple[float, float]]]:
    p = cache_path(src)
    if not p.exists():
        return None, {}
    d = json.loads(p.read_text())
    ov = {int(k): tuple(v) for k, v in d.get("overrides", {}).items()}
    if d.get("version") != CACHE_VERSION:
        return None, ov
    return ClubTrack.from_json(d), ov


# ------------------------------------------------------------------ report

ORDER = ["P2", "P3", "top", "P5", "P6", "impact"]


def verdict(m: dict) -> str:
    """One word for a checkpoint: on plane / steep / flat (shaft angle) or, when the shaft is
    pointing at the camera, by where the clubhead is relative to the plane lines."""
    if m["foreshortened"]:
        return {"in": "on plane", "under": "under", "over": "over"}[m["zone"]]
    a = m["angle_vs_plane"]
    return "on plane" if abs(a) <= 10 else "steep" if a > 0 else "flat"


def downswing_summary(ct: ClubTrack) -> dict:
    """Where the clubhead travelled relative to the plane lines from P5 (or the top) to impact."""
    cp = ct.checkpoints
    a = cp.get("P5", ct.top)
    b = ct.impact - 1  # last frame before the strike
    zones = [ct.zone(ct.head[ct.at(i)]) for i in range(a, b + 1)]
    counts = {z: sum(1 for zz, _ in zones if zz == z) for z in ("in", "under", "over")}
    worst = max(zones, key=lambda z: z[1]) if zones else ("in", 0.0)
    return {"from": a, "to": b, "counts": counts, "worst": worst[0], "worst_cm": ct.cm(worst[1])}


def report(ct: ClubTrack, log=print) -> None:
    u = "cm" if ct.mm_per_px else "px"
    log(f"swing plane (2D, down-the-line): shaft plane {ct.plane_incline:.0f} deg above horizontal")
    for name in ORDER:
        if name not in ct.checkpoints:
            continue
        i = ct.checkpoints[name]
        if not ct.has(i) or name in ("top", "impact"):
            continue
        m = ct.metrics(i)
        bits = [f"{name:<4} f{i:<4} {verdict(m):<9} shaft {m['angle_vs_plane']:+5.0f} deg vs plane"]
        if m["foreshortened"]:
            bits.append("(shaft points at the camera: angle unreliable)")
        if m["aim_cm"] is not None:
            side = "outside" if m["aim_cm"] > 0 else "inside"
            bits.append(f"butt aims {abs(m['aim_cm']):.0f} {u} {side} the ball")
        bits.append(f"clubhead {m['head_vs_hands']} hands")
        if m["flag"] == "estimated":
            bits.append("[estimated]")
        log("  " + ", ".join(bits))
    s = downswing_summary(ct)
    c = s["counts"]
    tot = max(1, sum(c.values()))
    log(f"  P5 to impact (f{s['from']}-f{s['to']}): clubhead between the plane lines in {c['in']}/{tot} frames, "
        f"under the shaft plane in {c['under']}, over the shoulder plane in {c['over']}")

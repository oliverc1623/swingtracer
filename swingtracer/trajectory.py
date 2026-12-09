"""Image-space flight curve and its timing.

Geometry: a monotone cubic (PCHIP) spline through
    tee -> auto-tracked flight points -> user-clicked points (apex, ..., landing)
parametrised by chord length, then a penalised smoothing fit (`smooth`):
stay close to every point, but avoid sharp bends. Interpolating exactly
makes a corner wherever the path turns quickly, e.g. a ball that drifts left
on the way up and fades right after the apex. Tee and landing stay pinned.

Timing follows what a real drive does on screen from down-the-line. A 3D
sim (drag + backspin lift, ~220 m carry, ~6 s hang) projected to a camera
behind the ball gives: ~80% of the on-screen climb in the first 0.2 s, 98% by
1 s, the on-screen peak at ~27% of the flight (well before the ball's real
apex, since the camera sees elevation angle, not height), then a slow descent
that speeds up toward the landing. So:
  1. tracked sightings: the head sits exactly on the real ball;
  2. climb: keeps decelerating at the ball's observed rate (an exponential
     matched to its last measured speed) and arrives gently at the apex at
     apex_frac of the flight time;
  3. descent: from rest at the apex, easing in (s^1.6, fit to the sim).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def pchip(x: np.ndarray, y: np.ndarray, xq: np.ndarray) -> np.ndarray:
    """Fritsch-Carlson monotone cubic interpolation (x strictly increasing)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    h = np.diff(x)
    delta = np.diff(y) / h
    n = len(x)
    d = np.zeros(n)
    if n == 2:
        d[:] = delta[0]
    else:
        for k in range(1, n - 1):
            if delta[k - 1] * delta[k] > 0:
                w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
                d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
        # One-sided, shape-preserving end slopes.
        for k, (h0, h1, d0, d1) in ((0, (h[0], h[1], delta[0], delta[1])),
                                    (n - 1, (h[-1], h[-2], delta[-1], delta[-2]))):
            s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
            if np.sign(s) != np.sign(d0):
                s = 0.0
            elif np.sign(d0) != np.sign(d1) and abs(s) > abs(3 * d0):
                s = 3 * d0
            d[k] = s
    i = np.clip(np.searchsorted(x, xq) - 1, 0, n - 2)
    t = (xq - x[i]) / h[i]
    h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
    h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
    return h00 * y[i] + h10 * h[i] * d[i] + h01 * y[i + 1] + h11 * h[i] * d[i + 1]


SMOOTH_SAMPLES = 600  # the smoothing strength is calibrated for this many samples


def smooth_curve(guide: np.ndarray, knot_idx: list[int], smooth: float,
                 knot_weight: float = 30.0) -> np.ndarray:
    """Penalised least-squares smoothing of a dense polyline.

    Minimises sum w_j |c_j - guide_j|^2 + lam * sum |third difference of c|^2,
    with extra weight at the knots (where the real/clicked points are) and the
    two ends pinned. Uses third differences so arcs keep their size instead of
    shrinking. With a fixed sample count the result doesn't depend on output
    resolution. smooth=1 rounds tight turns while staying within ~0.25% of the
    frame of every point.
    """
    n = len(guide)
    if smooth <= 0 or n < 5:
        return guide
    w = np.ones(n)
    for j in knot_idx:
        w[j] += knot_weight
    w[0] = w[-1] = 1e8
    D = np.diff(np.eye(n), 3, axis=0)
    return np.linalg.solve(np.diag(w) + smooth * 1e7 * (D.T @ D), w[:, None] * guide)


@dataclass
class Flight:
    pts: np.ndarray  # (M, 2) dense polyline from tee to landing
    arc: np.ndarray  # (M,) cumulative arc length
    knots: np.ndarray  # (K, 2)
    launch_frame: float
    end_frame: float
    t_table: np.ndarray  # frames (dense)
    u_table: np.ndarray  # arc length reached at those frames (non-decreasing)

    @property
    def length(self) -> float:
        return float(self.arc[-1])

    def progress(self, frame: float) -> float:
        """Arc length the tracer head has reached at a (fractional) frame."""
        if frame <= self.t_table[0]:
            return 0.0
        if frame >= self.t_table[-1]:
            return self.length
        return float(np.interp(frame, self.t_table, self.u_table))

    def point_at(self, s: float) -> np.ndarray:
        s = float(np.clip(s, 0, self.length))
        return np.array([np.interp(s, self.arc, self.pts[:, 0]), np.interp(s, self.arc, self.pts[:, 1])])

    def polyline_between(self, a: float, b: float) -> np.ndarray:
        """Curve points between arc lengths a < b, with interpolated ends."""
        a, b = max(0.0, a), min(b, self.length)
        inner = self.pts[(self.arc > a) & (self.arc < b)]
        return np.vstack([self.point_at(a), inner, self.point_at(b)])

    def polyline_until(self, s: float) -> np.ndarray:
        """Curve points from the tee up to arc length s (with an interpolated head)."""
        if s <= 0:
            return self.pts[:1]
        j = int(np.searchsorted(self.arc, s))
        if j >= len(self.arc):
            return self.pts
        f = (s - self.arc[j - 1]) / max(self.arc[j] - self.arc[j - 1], 1e-9)
        head = self.pts[j - 1] + f * (self.pts[j] - self.pts[j - 1])
        return np.vstack([self.pts[:j], head])


def build_flight(tee: tuple[float, float],
                 tracked: list[tuple[int, float, float]],
                 clicked: list[tuple[float, float]],
                 impact_frame: int,
                 fps: float,
                 flight_time: float = 6.0,
                 apex_frac: float = 0.3,
                 smooth: float = 1.0,
                 samples: int = 1500) -> Flight:
    """tee/tracked/clicked are in output-pixel coordinates; clicked ends at the landing."""
    if len(clicked) < 2:
        raise ValueError("need at least two clicked points (apex and landing)")
    knots = [tee] + [(x, y) for _, x, y in tracked] + list(clicked)
    if not tracked:
        # Shape the launch: real tracers shoot up steeply, then bend over.
        apex = min(clicked, key=lambda p: p[1])
        knots.insert(1, (tee[0] + 0.1 * (apex[0] - tee[0]), tee[1] + 0.6 * (apex[1] - tee[1])))
    k = np.array(knots, float)
    # Drop near-duplicate consecutive knots (would make the parameter non-increasing).
    keep = np.r_[True, np.hypot(*np.diff(k, axis=0).T) > 1.0]
    k = k[keep]
    if len(k) < 2:
        raise ValueError("clicked points coincide with the ball; click apex and landing away from it")

    chord = np.r_[0.0, np.cumsum(np.hypot(*np.diff(k, axis=0).T))]
    t = np.linspace(0, chord[-1], SMOOTH_SAMPLES)
    guide = np.stack([pchip(chord, k[:, 0], t), pchip(chord, k[:, 1], t)], 1)
    knot_idx = [int(round(c / chord[-1] * (SMOOTH_SAMPLES - 1))) for c in chord[1:-1]]
    coarse = smooth_curve(guide, knot_idx, smooth)
    # Resample densely for drawing (segments are already short; linear is fine).
    tt = np.linspace(0, SMOOTH_SAMPLES - 1, samples)
    i = np.arange(SMOOTH_SAMPLES)
    pts = np.stack([np.interp(tt, i, coarse[:, 0]), np.interp(tt, i, coarse[:, 1])], 1)
    arc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]

    launch = impact_frame - 0.5  # ball left somewhere between the two frames
    end = launch + flight_time * fps
    total = float(arc[-1])
    apex_u = float(arc[int(np.argmin(pts[:, 1]))])  # highest point on screen

    anchors = [(launch, 0.0)]
    for f, x, y in tracked:
        # Arc length at the curve sample nearest this tracked point.
        j = int(np.argmin(np.hypot(pts[:, 0] - x, pts[:, 1] - y)))
        if f > anchors[-1][0] and arc[j] > anchors[-1][1]:
            anchors.append((float(f), float(arc[j])))
    t_tab, u_tab = _timing_table(anchors, apex_u, total, launch, end, apex_frac, fps)
    return Flight(pts, arc, k, launch, float(t_tab[-1]), t_tab, u_tab)


DESCENT_POWER = 1.6  # descent eases in like s^1.6 (fit to the projected sim)
NO_TRACK_RATE = 8.0  # 1/s: without sightings, ~80% of the climb in the first 0.2 s


def _climb_rate(v0: float, dist: float, dur: float) -> float:
    """k such that u(t) = dist * (1-e^-kt)/(1-e^-k*dur) starts at speed v0."""
    target = v0 / dist
    f = lambda k: k / -np.expm1(-k * dur)  # noqa: E731  (initial speed / dist)
    if target <= 1.0 / dur * 1.0001:  # can't decelerate and still arrive in time
        return 1e-9  # ~linear
    lo, hi = 1e-9, 1.0
    while f(hi) < target:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return (lo + hi) / 2


def _timing_table(anchors, apex_u, total, launch, end, apex_frac, fps):
    ts, us = [anchors[0][0]], [0.0]
    for (t0, u0), (t1, u1) in zip(anchors, anchors[1:]):  # real sightings
        ts.append(t1)
        us.append(u1)
    te, ue = anchors[-1]
    v_e = (ue - anchors[-2][1]) / (te - anchors[-2][0]) if len(anchors) >= 2 else None

    # Climb to the apex, continuing the observed deceleration.
    td, ud = te, ue
    if apex_u > ue + 1:
        t_apex = max(launch + apex_frac * (end - launch), te + 0.3 * fps)
        dist, dur = apex_u - ue, t_apex - te
        k = _climb_rate(v_e, dist, dur) if v_e else NO_TRACK_RATE / fps
        tau = np.linspace(0, dur, max(2, int(dur * 4)))[1:]
        ts += list(te + tau)
        us += list(ue + dist * np.expm1(-k * tau) / np.expm1(-k * dur))
        td, ud = t_apex, apex_u

    # Descent from rest at the apex, speeding up toward the landing.
    if end <= td + 0.5 * fps:  # sightings/apex run past the requested flight time
        end = td + 0.5 * fps
    sd = np.linspace(0, 1, max(2, int((end - td) * 4)))[1:]
    ts += list(td + sd * (end - td))
    us += list(ud + (total - ud) * sd**DESCENT_POWER)

    return np.array(ts), np.maximum.accumulate(np.array(us))

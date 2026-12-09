"""TV-style tracer drawing: soft coloured glow + hot core, tapering with distance."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .trajectory import Flight

COLORS = {  # BGR
    "red": (40, 40, 255),
    "yellow": (0, 220, 255),
    "white": (255, 255, 255),
    "blue": (255, 160, 40),
    "green": (80, 255, 80),
}


@dataclass
class Style:
    color: tuple[int, int, int] = COLORS["red"]
    core_px: float = 9.0  # core thickness at the tee (output px)
    taper: float = 0.65  # fraction of thickness lost by the landing point
    glow_scale: float = 2.5  # glow thickness relative to the core
    glow_alpha: float = 0.45  # glow opacity (alpha-over, so it stays coloured on bright sky)

    @classmethod
    def for_size(cls, width: int, color: str = "red") -> "Style":
        return cls(color=COLORS.get(color, COLORS["red"]), core_px=max(2.0, width * 0.005))


def _chunks(poly: np.ndarray, start: float, n: int):
    """Split a polyline into n runs (sharing endpoints) with each run's mid arc length.

    `start` is the arc length of poly[0] along the whole flight.
    """
    seg = np.r_[0.0, np.cumsum(np.hypot(*np.diff(poly, axis=0).T))]
    edges = np.unique(np.linspace(0, len(poly) - 1, n + 1).astype(int))
    for a, b in zip(edges[:-1], edges[1:]):
        yield poly[a : b + 1], start + (seg[a] + seg[b]) / 2


def draw(frame: np.ndarray, flight: Flight, s: float, style: Style, head: bool = True,
         tail_start: float | None = None) -> np.ndarray:
    """Return a copy of `frame` with the tracer drawn up to arc length s.

    tail_start=None draws a solid line from the tee. Otherwise only the part
    from tail_start to s is drawn as a comet: full strength at the head,
    fading out and thinning toward the tail end.
    """
    comet = tail_start is not None
    start = max(0.0, tail_start) if comet else 0.0
    if s <= 1.0 or s - start <= 1.0:
        return frame
    poly = flight.polyline_between(start, s)
    if len(poly) < 2:
        return frame
    n_chunks = 48 if comet else 16

    def fade(u: float) -> float:  # 0 at the tail end -> 1 at the head
        return float(np.clip((u - start) / (s - start), 0, 1)) ** 1.5 if comet else 1.0

    def width(u: float, base: float) -> float:
        w = base * (1 - style.taper * u / flight.length)
        return w * (0.3 + 0.7 * fade(u)) if comet else w
    h, w = frame.shape[:2]
    glow_w = style.core_px * style.glow_scale
    pad = int(glow_w * 3) + 4
    x0, y0 = np.maximum(np.floor(poly.min(0)).astype(int) - pad, 0)
    x1, y1 = np.minimum(np.ceil(poly.max(0)).astype(int) + pad, [w, h])
    rw, rh = x1 - x0, y1 - y0
    if rw <= 0 or rh <= 0:  # curve lies entirely outside the frame
        return frame
    local = poly - [x0, y0]

    # Glow at quarter resolution, blurred, upsampled (exactly 4x, then cropped).
    ds = 4
    gsmall = np.zeros((-(-rh // ds), -(-rw // ds)), np.uint8)
    for run, u in _chunks(local / ds, start, n_chunks):
        t = max(1, int(round(width(u, glow_w) / ds)))
        cv2.polylines(gsmall, [np.round(run).astype(np.int32)], False, int(255 * fade(u)), t, cv2.LINE_AA)
    gsmall = cv2.GaussianBlur(gsmall.astype(np.float32) / 255, (0, 0), glow_w / ds * 0.6)
    glow = cv2.resize(gsmall, None, fx=ds, fy=ds, interpolation=cv2.INTER_LINEAR)[:rh, :rw, None]

    # Core and a thinner hot centre at full resolution, sub-pixel anti-aliased.
    shift = 3
    one = 1 << shift

    def stroke(width_scale: float) -> np.ndarray:
        m = np.zeros((rh, rw), np.uint8)
        for run, u in _chunks(local, start, n_chunks):
            t = max(1, int(round(width(u, style.core_px * width_scale))))
            cv2.polylines(m, [np.round(run * one).astype(np.int32)], False, int(255 * fade(u)), t,
                          cv2.LINE_AA, shift)
        if head:
            r = width(s, style.core_px * width_scale) * 0.75
            hx, hy = local[-1]
            cv2.circle(m, (int(hx * one), int(hy * one)), max(1, int(r * one)), 255, -1, cv2.LINE_AA, shift)
        return cv2.GaussianBlur(m, (0, 0), 0.6).astype(np.float32)[..., None] / 255

    core, hot = stroke(1.0), stroke(0.4)

    out = frame.copy()
    roi = out[y0:y1, x0:x1].astype(np.float32)
    color = np.array(style.color, np.float32)
    hot_col = color * 0.4 + 255 * 0.6
    a = np.clip(glow * style.glow_alpha, 0, 1)
    roi = roi * (1 - a) + color * a
    roi = roi * (1 - core) + color * core
    roi = roi * (1 - hot) + hot_col * hot
    out[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)
    return out

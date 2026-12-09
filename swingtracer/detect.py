"""Find the ball at address, the impact frame, and the first in-flight positions.

Works on downscaled analysis frames (default 720 px wide) and returns
coordinates in that analysis space.

Pipeline:
1. Candidates: ball-sized spots that differ from their local background
   (brighter *or* darker; under a covered bay the ball is often a lit
   crescent with a shaded body).
2. Each candidate's colour over time is fit with a single step. The ball is
   steady on the tee, then abruptly and permanently replaced by the empty
   tee. Balls in the tray never step; legs/club change gradually or often.
3. The real ball is the step candidate followed by the longest chain of
   small blobs moving up and away along a decelerating line. Distant range
   balls that the golfer covers at the finish also "step", and so does the
   club's shadow at takeaway, but no ball flies away from them.

Audio is deliberately not used for impact: at a driving range neighbouring
bays' strikes are often louder than yours (the sample clip's loudest click is
someone else's, 1.2 s after impact), and phones add A/V latency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Detection:
    ball: tuple[float, float] | None  # address position (analysis px)
    ball_radius: float  # analysis px
    impact_frame: int | None  # first frame with the ball gone from the tee
    flight: list[tuple[int, float, float]] = field(default_factory=list)  # (frame, x, y)
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- candidates

def _spots(frame: np.ndarray, scale: float) -> list[tuple[float, float, float]]:
    """Ball-sized blobs of local colour contrast (difference-of-Gaussians peaks)."""
    h = frame.shape[0]
    bg = cv2.medianBlur(frame, 31)
    c = np.abs(frame.astype(np.int16) - bg).max(2).astype(np.float32)
    out = []
    for s in (2.0 * scale, 3.0 * scale, 4.5 * scale):
        d = cv2.GaussianBlur(c, (0, 0), s) - cv2.GaussianBlur(c, (0, 0), 2 * s)
        k = int(3 * s) | 1
        peaks = (d == cv2.dilate(d, np.ones((k, k), np.uint8))) & (d > 12)
        peaks[: int(h * 0.4)] = False  # in a DTL frame the ball is in the lower part
        ys, xs = np.nonzero(peaks)
        out += [(float(x), float(y), s * 1.414) for x, y in zip(xs, ys)]
    return out


def _disk_series(frames: list[np.ndarray], cx: float, cy: float, rr: float) -> np.ndarray:
    """Mean BGR inside a small disk, per frame -> (n, 3)."""
    h, w = frames[0].shape[:2]
    rr = max(1.5, rr)
    x0, x1 = int(max(cx - rr, 0)), int(min(cx + rr + 1, w))
    y0, y1 = int(max(cy - rr, 0)), int(min(cy + rr + 1, h))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = np.hypot(xx - cx, yy - cy) <= rr
    return np.stack([f[y0:y1, x0:x1][m].mean(0) for f in frames]).astype(np.float32)


def _step_fit(p: np.ndarray, min_before: int, min_after: int) -> tuple[float, int]:
    """Best single change point in a colour series: (score, first frame after the step)."""
    n = len(p)
    best = (0.0, -1)
    for t in range(min_before, n - min_after + 1):
        a, b = np.median(p[:t], 0), np.median(p[t:], 0)
        contrast = float(np.abs(a - b).max())
        # Clipped mean: a club passing over for a frame or two costs little,
        # but putting the wrong side of the step into a segment costs a lot.
        dev_a = float(np.minimum(np.abs(p[:t] - a).max(1), 60).mean())
        dev_b = float(np.minimum(np.abs(p[t:] - b).max(1), 60).mean())
        score = contrast / (8.0 + dev_a + 2.0 * dev_b)  # the empty tee must be very steady
        if score > best[0]:
            best = (score, t)
    return best


def _impact_from_series(p: np.ndarray, t: int, stay_gone: int = 5) -> int:
    """First frame from which the spot stays 'empty' (tolerates a club passing over)."""
    before, after = np.median(p[:t], 0), np.median(p[t:], 0)
    gone = np.abs(p - after).max(1) < np.abs(p - before).max(1)
    i = t
    while i - 1 >= 0 and gone[i - 1 : i - 1 + stay_gone].all():
        i -= 1
    while i < len(p) - stay_gone and not gone[i : i + stay_gone].all():
        i += 1
    return i


# -------------------------------------------------------------------- flight

# Motion limits below are per frame at 30 fps; Motion rescales them to the clip's frame rate.
MAX_SKIP = 2  # frames the ball may go unseen (it crosses the golfer, the club, a tree)
RATIO_LO, RATIO_HI = 0.35, 0.97  # frame-to-frame change in on-screen speed while the ball climbs
RATIO_DRIFT = (0.15, 0.25)  # how far that ratio may fall / rise from one step to the next
ISOLATION = 4  # px around a blob that must be nearly free of other motion
GROW_BUDGET = 400  # blob-set tests per chain; far more than a real flight needs


class Motion:
    """Moving blobs per frame, computed once and shared by every ball candidate.

    A moving ball shows up in both |F[k]-F[k-1]| and |F[k]-F[k+1]|; static
    range balls don't. Columns are x, y, extent, area.
    """

    def __init__(self, frames: list[np.ndarray], fps: float = 30.0):
        self.frames = frames
        self.q = q = 30.0 / fps  # 30 fps frames per frame of this clip
        self.max_skip = min(6, max(1, round(MAX_SKIP / q)))
        self.lo, self.hi = RATIO_LO ** q, RATIO_HI ** q
        self.drift = (RATIO_DRIFT[0] * q, RATIO_DRIFT[1] * q)
        self.max_frames = max(8, round(fps))  # follow the ball for up to a second
        self._blobs: dict[int, np.ndarray] = {}
        self._diffs: dict[int, np.ndarray] = {}
        self.chains: dict[tuple, tuple[float, list[tuple[int, float, float]]]] = {}

    def _diff(self, k: int) -> np.ndarray:
        """max-over-channels |F[k] - F[k-1]|."""
        if k not in self._diffs:
            self._diffs[k] = cv2.absdiff(self.frames[k], self.frames[k - 1]).max(2)
        return self._diffs[k]

    def blobs(self, k: int) -> np.ndarray:
        if k not in self._blobs:
            m = np.minimum(self._diff(k), self._diff(k + 1))
            mask = (m > 25).astype(np.uint8)
            nlab, lab, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
            peak = np.zeros(nlab, np.float32)
            on = lab > 0
            np.maximum.at(peak, lab[on], m[on])
            # A ball in the air is a lone speck. A swinging golfer and club are dense
            # clusters of fragments, so count the other moving pixels just around each blob.
            h, w = mask.shape
            x, y, bw, bh, area = stats.T
            x0, x1 = np.clip(x - ISOLATION, 0, w), np.clip(x + bw + ISOLATION, 0, w)
            y0, y1 = np.clip(y - ISOLATION, 0, h), np.clip(y + bh + ISOLATION, 0, h)
            ii = cv2.integral(mask)
            crowd = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0] - area
            rows = np.column_stack([cents, np.maximum(bw, bh), area])
            # Single pixels are compression noise; faint blobs are shadows and foliage.
            self._blobs[k] = rows[(np.arange(nlab) > 0) & (area >= 2) & (peak >= 35) & (crowd <= area / 4)]
        return self._blobs[k]


def _geo(ratio, gap: int):
    """Distance covered in `gap` frames, in units of the last step, if each step is `ratio` x the one before."""
    return sum(ratio ** j for j in range(1, gap + 1))


def _ratio(q: np.ndarray, gap: int) -> np.ndarray:
    """Inverse of _geo."""
    if gap == 1:
        return q
    rho = (q / gap) ** (2 / (gap + 1))
    for _ in range(4):  # Newton
        rho = rho - (_geo(rho, gap) - q) / sum(j * rho ** (j - 1) for j in range(1, gap + 1))
    return rho


def _grow(motion: Motion, stop: int, extent: float, k: int, x: float, y: float,
          ux: float, uy: float, v: float, rho: float | None, budget: list[int]
          ) -> tuple[float, list[tuple[int, float, float]]]:
    """Longest continuation of a flight that is at (x, y) in frame k.

    (ux, uy) is its heading, v its last per-frame step, rho the last step
    ratio, extent its blob size. From down-the-line the ball keeps to a
    nearly straight line while each step is a fraction of the one before,
    that fraction changes slowly, and the blob only shrinks. A cap, a hand
    or a club head doesn't move like that for long.
    """
    max_extent = max(4.0, extent + 1)
    lo = motion.lo if rho is None else max(motion.lo, rho - motion.drift[0])
    hi = motion.hi if rho is None else min(motion.hi, rho + motion.drift[1])
    best: tuple[float, list] = (0.0, [])
    for gap in range(1, motion.max_skip + 2):
        if k + gap >= stop or budget[0] <= 0:
            break
        budget[0] -= 1
        B = motion.blobs(k + gap)
        dx, dy = B[:, 0] - x, B[:, 1] - y
        fwd, perp = dx * ux + dy * uy, np.abs(dx * uy - dy * ux)
        dist = np.hypot(dx, dy)
        ok = ((B[:, 2] <= max_extent) & (dy < 0) & (fwd >= 1.5) & (perp <= np.maximum(1.0, 0.3 * fwd))
              & (dist >= v * _geo(lo, gap) - 0.5) & (dist <= v * _geo(hi, gap) + 0.5))
        for c in np.nonzero(ok)[0]:
            r_c = float(np.clip(_ratio(dist[c] / v, gap), lo, hi))
            w = min(1.0, dist[c] / 8)  # short steps are too noisy to steer by
            nx, ny = (1 - w) * ux + w * dx[c] / dist[c], (1 - w) * uy + w * dy[c] / dist[c]
            nn = float(np.hypot(nx, ny))
            score, tail = _grow(motion, stop, float(B[c, 2]), k + gap, float(B[c, 0]), float(B[c, 1]),
                                nx / nn, ny / nn, v * r_c ** gap, r_c, budget)
            score += 1.0 - 0.4 * (gap - 1)
            if score > best[0]:
                best = (score, [(k + gap, float(B[c, 0]), float(B[c, 1]))] + tail)
    return best


def find_flight(frames: list[np.ndarray], ball: tuple[float, float], r: float,
                impact: int, fps: float = 30.0) -> list[tuple[int, float, float]]:
    """Track the ball for as long as it is visible after impact: [(frame, x, y), ...]."""
    return _flight(Motion(frames, fps), ball, r, impact)[1]


def _flight(motion: Motion, ball: tuple[float, float], r: float,
            impact: int) -> tuple[float, list[tuple[int, float, float]]]:
    """(score, sightings) of the best flight leaving `ball` at `impact`.

    Rather than following the strongest blob frame by frame, which hops onto
    the golfer's cap or the club as soon as the ball passes them, this takes
    the longest chain of blobs that moves the way a ball does (see _grow),
    and lets the ball go missing for a couple of frames. The score is the
    number of sightings, less a little for every frame skipped.
    """
    frames, q = motion.frames, motion.q
    h = frames[0].shape[0]
    first = max(impact, 1)  # needs both neighbours: k-1 >= 0 and k+1 < n
    max_extent = r * 5 + 4  # motion blur can stretch the ball
    best: tuple[float, list] = (0.0, [])
    for k1 in range(first, min(first + motion.max_skip + 1, len(frames) - 1)):
        stop = min(k1 + motion.max_frames, len(frames) - 1)
        B = motion.blobs(k1)
        dx, dy = B[:, 0] - ball[0], B[:, 1] - ball[1]
        dist = np.hypot(dx, dy)
        # First sighting: a real blob, above the tee, inside the launch cone (~45 deg of vertical).
        ok = ((B[:, 3] >= 4) & (B[:, 2] <= max_extent) & (dy < -r) & (np.abs(dx) <= 0.7 * dist)
              & (dist >= 2 * r) & (dist <= h * 0.35 * q * (k1 - impact + 1)))
        for i1 in np.nonzero(ok)[0]:
            x1, y1 = float(B[i1, 0]), float(B[i1, 1])
            ux, uy = dx[i1] / dist[i1], dy[i1] / dist[i1]
            # The ball left part-way through a frame gap, so this first step only gives a
            # lower bound on its speed. The second sighting fixes it.
            v_min = dist[i1] / (k1 - impact + 1)
            for gap in range(1, motion.max_skip + 2):
                k2 = k1 + gap
                if k2 >= stop:
                    break
                C = motion.blobs(k2)
                ex, ey = C[:, 0] - x1, C[:, 1] - y1
                fwd, perp = ex * ux + ey * uy, np.abs(ex * uy - ey * ux)
                d2 = np.hypot(ex, ey)
                # Fast (a struck ball crosses a good part of the frame early on) and no bigger than before.
                ok2 = ((C[:, 3] >= 4) & (C[:, 2] <= B[i1, 2] + 2) & (ey < 0) & (fwd > 0) & (perp <= 0.3 * fwd)
                       & (d2 >= max(v_min * _geo(motion.lo, gap), 0.02 * h * q * gap))
                       & (d2 <= h * 0.35 * q * gap))
                for i2 in np.nonzero(ok2)[0]:
                    key = (k1, int(i1), k2, int(i2), stop)
                    if key not in motion.chains:
                        x2, y2 = float(C[i2, 0]), float(C[i2, 1])
                        motion.chains[key] = _grow(motion, stop, float(C[i2, 2]), k2, x2, y2, ex[i2] / d2[i2],
                                                   ey[i2] / d2[i2], d2[i2] / gap, None, [GROW_BUDGET])
                    score, tail = motion.chains[key]
                    # The tee lies on the launch line. This separates the ball from its own
                    # shadow on the mat, which vanishes in the same frame.
                    score += 2.0 - 0.4 * (k1 - first + gap - 1) - 10 * perp[i2] / d2[i2]
                    if score > best[0]:
                        best = (score, [(k1, x1, y1), (k2, float(C[i2, 0]), float(C[i2, 1]))] + tail)
            if best[0] == 0.0:  # a lone sighting is better than none
                best = (0.5, [(k1, x1, y1)])
    return best


# --------------------------------------------------------------------- entry

def detect(frames: list[np.ndarray], fps: float = 30.0) -> Detection:
    n = len(frames)
    w = frames[0].shape[1]
    scale = w / 720.0

    cands: list[tuple[float, float, float]] = []
    for i in sorted({int(n * f) for f in (0.05, 0.2, 0.35, 0.5)}):
        for c in _spots(frames[i], scale):
            if all(np.hypot(c[0] - d[0], c[1] - d[1]) > max(c[2], d[2]) for d in cands):
                cands.append(c)

    min_before, min_after = max(5, n // 10), max(5, n // 12)
    head, tail = slice(0, max(5, n // 4)), slice(-max(5, n // 8), None)
    scored = []
    for cx, cy, r in cands:
        p = _disk_series(frames, cx, cy, r * 0.6)
        # Cheap prefilter: start and end of clip must look different.
        if np.abs(np.median(p[head], 0) - np.median(p[tail], 0)).max() < 30:
            continue
        score, t = _step_fit(p, min_before, min_after)
        if score > 3.0:
            scored.append((score, cx, cy, r, p, t))
    if not scored:
        return Detection(None, 0.0, None, notes=["ball at address not found; click it in the picker"])

    # The ball is the candidate something flies away from. The step alone can't tell:
    # in sun the club's shadow leaves the mat at takeaway with a cleaner step than the ball.
    motion = Motion(frames, fps)
    best, best_key = None, None
    for score, cx, cy, r, p, t in sorted(scored, key=lambda s: -s[0])[:400]:
        impact = _impact_from_series(p, t)
        fscore, flight = _flight(motion, (cx, cy), r, impact)
        key = (round(fscore, 3), score)  # most convincing flight, then cleanest step
        if best_key is None or key > best_key:
            best, best_key = Detection((cx, cy), r, impact, flight), key
    if len(best.flight) < 2:
        best.notes.append("no clear ball flight found; check the detected ball in the picker")
    return best

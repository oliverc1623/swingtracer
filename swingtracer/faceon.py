"""Face-on swing analysis from pose landmarks: sway lines, weight shift, tilt and tempo.

The camera faces the golfer, so the target is to one side of the frame. All
lateral numbers are relative to address and signed "+ = toward the target":

- head: ear midpoint, lateral and up/down
- pelvis: midpoint of the two hip joints (MediaPipe hip landmarks are joint
  centres, not the outside of the pelvis, so the sway lines are drawn through
  the joints)
- lead / trail hip: the hip joints themselves
- spine tilt: line from mid-hip to mid-shoulder vs vertical, + = upper body
  leaning away from the target (the normal face-on tilt at address and impact)
- shoulder / hip tilt: line angle vs horizontal, + = lead side higher

Lead and trail are assigned by which side of the other each landmark is on,
not by MediaPipe's left/right labels, which can swap when the body turns.

Scale: face-on the ball sits well in front of the body (closer to the camera),
so the ball's size gives too few mm per px at the body. The preferred scale is
the golfer's height (--height-cm). The ball is the fallback.

Top: the frame where the club stops going back and turns around (the usual
tempo reference times the top this way). The hands' highest point is a poor
proxy face-on: the hands can sit at the same height for 0.3 s while the club
keeps going back and starts down, and the wrist landmarks jump when the hands
are behind the head. So the clubhead is tracked as the moving pixel farthest
from the shoulders (above the hips and off the body); the top is where its
smoothed speed bottoms out. If the dip isn't clear, the hands' top is kept.

Impact: the DTL ball detector (detect.py) doesn't work face-on, so the ball is
found here: a white or yellow (range ball), ball-sized blob on the mat below the feet at the top of the
backswing (the club is away from it then), then the frame from which it's gone.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import video
from .coach import THRESH
from .detect import _disk_series, _impact_from_series, _step_fit
from .head import BALL_MM, EAR_TO_HEEL, _address, _events, _fill

L_EAR, R_EAR, L_SH, R_SH, L_HIP, R_HIP = 7, 8, 11, 12, 23, 24
L_HEEL, R_HEEL, L_TOE, R_TOE = 29, 30, 31, 32

# Colour thresholds (cm). Provisional: they only pick green/amber/red.
# HUD colour bands, shared with the coach (coach.THRESH) so a red number and a tip always agree.
TRAIL_SWAY_CM = THRESH["trail_sway_cm"]  # trail hip moving away from the target, beyond its address line
HEAD_TOWARD_CM = THRESH["head_toward_cm"]  # head moving toward the target before impact
HEAD_AWAY_CM = THRESH["head_away_cm"]  # head moving away from the target (some is normal in the backswing)
PELVIS_IMPACT_CM = THRESH["pelvis_impact_cm"]  # pelvis toward target at impact: >= first green, < second red
TEMPO_REF = THRESH["tempo_ref"]  # commonly quoted backswing:downswing ratio, shown as a reference mark


def _series(pose: dict, k: int) -> list:
    return [None if f is None else f[k][:2] for f in pose["lm"]]


def _smooth(a: np.ndarray, k: int) -> np.ndarray:
    """Centred moving average over k frames (k odd), edges held."""
    if k <= 1:
        return a
    p = k // 2
    ap = np.pad(a, ((p, p), (0, 0)), mode="edge")
    ker = np.ones(k) / k
    return np.stack([np.convolve(ap[:, j], ker, "valid") for j in range(a.shape[1])], 1)


def _lead_trail(a: np.ndarray, b: np.ndarray, target: float) -> tuple[np.ndarray, np.ndarray]:
    lead_is_a = ((a[:, 0] - b[:, 0]) * target > 0)[:, None]
    return np.where(lead_is_a, a, b), np.where(lead_is_a, b, a)


@dataclass
class FaceOnTrack:
    s: dict  # name -> (n, 2) pose px: head, pelvis, lead_hip, trail_hip, lead_sh, trail_sh, mid_sh
    ref: dict  # name -> (2,) at address
    px_w: int
    px_h: int
    fps: float
    mm_per_px: float | None
    scale_src: str  # "height", "ball" or ""
    target: float  # +1 if the target is toward +x
    address: int  # last still frame; the takeaway starts right after
    top: int
    impact: int  # first frame with the ball gone (or the hands' low point when estimated)
    impact_t: float  # strike time in frames (impact - 0.5 when the ball was seen to leave)
    impact_estimated: bool
    tee: tuple[float, float] | None  # ball at address, fractions of the frame
    heel_y: float  # planted-heel line at address, pose px
    implied_height_cm: float | None = None
    hand_top: int | None = None  # the hands' highest point (the top before the club-based refinement)
    top_src: str = "hands"  # "club", "hands" or "manual"

    # -- basics ---------------------------------------------------------------
    @property
    def n(self) -> int:
        return len(self.s["head"])

    @property
    def unit(self) -> str:
        return "cm" if self.mm_per_px else "px"

    def _conv(self, d_px: float) -> float:
        return d_px * self.mm_per_px / 10 if self.mm_per_px else d_px

    def at(self, name: str, t: float) -> np.ndarray:
        a = self.s[name]
        t = min(max(t, 0.0), self.n - 1.0)
        i = int(np.floor(t))
        j = min(i + 1, self.n - 1)
        return a[i] + (a[j] - a[i]) * (t - i)

    def point(self, name: str, t: float, W: int) -> np.ndarray:
        return self.at(name, t) * W / self.px_w

    def ref_point(self, name: str, W: int) -> np.ndarray:
        return self.ref[name] * W / self.px_w

    # -- metrics (+ = toward target / higher / leaning away from target) -------
    def dx(self, name: str, t: float) -> float:
        return self._conv((self.at(name, t)[0] - self.ref[name][0]) * self.target)

    def head_dy(self, t: float) -> float:
        return self._conv(self.ref["head"][1] - self.at("head", t)[1])

    def spine_tilt(self, t: float) -> float:
        v = self.at("mid_sh", t) - self.at("pelvis", t)
        return float(np.degrees(np.arctan2(-v[0] * self.target, -v[1])))

    def _line_tilt(self, lead: str, trail: str, t: float) -> float:
        a, b = self.at(lead, t), self.at(trail, t)
        return float(np.degrees(np.arctan2(b[1] - a[1], abs(a[0] - b[0]) + 1e-6)))

    def shoulder_tilt(self, t: float) -> float:
        return self._line_tilt("lead_sh", "trail_sh", t)

    def hip_tilt(self, t: float) -> float:
        return self._line_tilt("lead_hip", "trail_hip", t)

    # -- tempo ----------------------------------------------------------------
    @property
    def backswing_s(self) -> float:
        return (self.top - self.address) / self.fps

    @property
    def downswing_s(self) -> float:
        return (self.impact_t - self.top) / self.fps

    @property
    def tempo_ratio(self) -> float:
        return self.backswing_s / max(self.downswing_s, 1e-6)

    @property
    def keyframes(self) -> dict[str, float]:
        return {"address": float(self.address), "top": float(self.top), "impact": self.impact_t}


# --------------------------------------------------------------------- top

def club_top(frames: dict[int, np.ndarray], lm: np.ndarray, i0: int, i1: int,
             fps: float) -> tuple[int | None, dict]:
    """Frame in [i0, i1] where the clubhead stops going back, or None if that isn't clear.

    frames: grayscale frames (pose resolution) for at least i0-1 .. i1. lm: (n, 33, 2)
    landmarks in pose px (club.landmarks). A moving-pixel count doesn't work: a thin
    shaft lights up about the same number of pixels at any speed. The clubhead's
    position does: it's the far end of what moved, measured from the shoulders.
    """
    from .club import body_mask, L_SH, R_SH, L_HIP, R_HIP
    some = next(iter(frames.values()))
    h, w = some.shape[:2]
    sc = w / 720
    kern = np.ones((max(3, round(9 * sc)) | 1,) * 2, np.uint8)
    min_area = max(4, round(8 * sc * sc))
    idx = [i for i in range(i0, i1 + 1) if i in frames and i - 1 in frames and i < len(lm)]
    pts = np.full((len(idx), 2), np.nan)
    for j, i in enumerate(idx):
        p = lm[i]
        sh = (p[L_SH] + p[R_SH]) / 2
        T = max(10.0, float(np.hypot(*(sh - (p[L_HIP] + p[R_HIP]) / 2))))
        hip_y = int((p[L_HIP, 1] + p[R_HIP, 1]) / 2)
        roi = np.zeros((h, w), bool)
        roi[:max(0, hip_y), max(0, int(sh[0] - 3 * T)):max(0, int(sh[0] + 3 * T))] = True
        body = cv2.dilate(body_mask(p, h, w).astype(np.uint8), kern) > 0
        m = ((cv2.absdiff(frames[i], frames[i - 1]) > 20) & roi & ~body).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        big = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= min_area]
        if not big:
            continue
        ys, xs = np.nonzero(np.isin(lab, big))
        far = np.argsort(np.hypot(xs - sh[0], ys - sh[1]))[-5:]
        pts[j] = xs[far].mean(), ys[far].mean()
    info = {"frames": idx, "head": pts}
    ok = ~np.isnan(pts[:, 0])
    if len(idx) < 5 or ok.sum() < 5:
        return None, info
    # Median-filter the track (the far point jumps when the shaft barely moves), then speed.
    f = np.array(idx, float)
    xy = np.stack([np.interp(f, f[ok], pts[ok, c]) for c in (0, 1)], 1)
    k = max(3, round(0.08 * fps) | 1)
    pad = np.pad(xy, ((k // 2, k // 2), (0, 0)), mode="edge")
    med = np.stack([np.median(pad[j:j + k], axis=0) for j in range(len(xy))])
    v = np.r_[np.nan, np.hypot(*(med[2:] - med[:-2]).T) / 2, np.nan]
    info.update(track=med, speed=v)
    inner = np.arange(1, len(v) - 1)
    j = inner[np.argmin(v[inner])]
    slow_lim = 0.5 * np.nanmedian(v)
    if not v[j] < 0.7 * slow_lim:
        return None, info
    # The clubhead can all but stop for a few frames at the top, so the slowest frame is arbitrary
    # within that pause. Take the stretch of slow frames and, in it, the point farthest along the
    # direction the clubhead was travelling as it arrived: where it turns around.
    s0 = s1 = j
    while s0 - 1 >= 1 and v[s0 - 1] < slow_lim:
        s0 -= 1
    while s1 + 1 <= len(v) - 2 and v[s1 + 1] < slow_lim:
        s1 += 1
    back = max(1, round(0.1 * fps))
    d = med[s0] - med[max(0, s0 - back)]
    if np.hypot(*d) < 1e-6:
        return idx[j], info
    proj = med[s0:s1 + 1] @ (d / np.hypot(*d))
    best = np.flatnonzero(proj >= proj.max() - 0.5)  # ties: the median track is flat at the turn
    info.update(pause=(idx[s0], idx[s1]))
    return idx[s0 + int(best[len(best) // 2])], info


# ---------------------------------------------------------------- ball / impact

def ball_mask(bgr: np.ndarray) -> np.ndarray:
    """Pixels that could be a golf ball: white, or the pale-to-saturated yellow of a range ball
    (OpenCV hue ~16-40 of 180; measured on a sunlit range ball: hue 20-37, saturation 80-180).
    The green mat and grass sit at hue ~60-80. A close joins the two halves of a ball split by
    its dark seam before the open removes speckle."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    white = (val > 165) & (sat < 70)
    yellow = (hue >= 16) & (hue <= 40) & (sat >= 60) & (val > 120)
    mask = (white | yellow).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def find_ball(info: video.VideoInfo, pose: dict, address: int, top: int) -> tuple[tuple[float, float], int] | None:
    """(ball at address as frame fractions, first frame with the ball gone), or None."""
    lm_a, lm_t = pose["lm"][address], pose["lm"][top]
    if lm_a is None or lm_t is None:
        return None
    feet = np.array([lm_a[k][:2] for k in (L_HEEL, R_HEEL, L_TOE, R_TOE)])
    W = 720
    frames_iter = video.read_frames(info, W)
    first = next(frames_iter)
    H = first.shape[0]
    stance = max(feet[:, 0].max() - feet[:, 0].min(), 0.08)
    x0 = int(max(0, (feet[:, 0].min() - 0.6 * stance) * W))
    x1 = int(min(W, (feet[:, 0].max() + 0.6 * stance) * W))
    y0 = int(min(H - 10, (feet[:, 1].max() + 0.005) * H))
    crops = [first[y0:, x0:x1].copy()]
    for f in frames_iter:
        crops.append(f[y0:, x0:x1].copy())
    if top >= len(crops):
        return None

    # White or yellow (range ball), round, ball-sized blobs at the top of the backswing.
    mask = ball_mask(crops[top])
    n, _, st, cen = cv2.connectedComponentsWithStats(mask)
    best = None
    for k in range(1, n):
        bw, bh, area = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT], st[k, cv2.CC_STAT_AREA]
        d = max(bw, bh)
        if not (0.006 * W <= d <= 0.04 * W) or not 0.6 <= bw / max(bh, 1) <= 1.7 or area < 0.5 * bw * bh:
            continue
        cx, cy = cen[k]
        p = _disk_series(crops, cx, cy, 0.35 * d)
        if top + 5 >= len(p) - 5:
            continue
        score, t = _step_fit(p, top + 1, 5)
        # The ball must be steady from address to the top (the club only covers it briefly at address).
        if t <= top or score < 2.0:
            continue
        if best is None or score > best[0]:
            best = (score, cx, cy, p, t)
    if best is None:
        return None
    _, cx, cy, p, t = best
    impact = _impact_from_series(p, t)
    return ((cx + x0) / W, (cy + y0) / H), impact


def _ball_diam(info: video.VideoInfo, tee: tuple[float, float], frame_idx: int) -> float | None:
    from .head import measure_ball
    return measure_ball(info, tee, frame_idx)


# --------------------------------------------------------------------- analyse

def _club_top(info: video.VideoInfo, pose: dict, hand_top: int, impact: int, fps: float) -> int | None:
    from .club import landmarks
    i0 = max(1, hand_top - round(0.4 * fps))
    i1 = min(hand_top + round(0.15 * fps), impact - round(0.1 * fps))
    if i1 - i0 < 4:
        return None
    frames = {}
    for i, f in enumerate(video.read_frames(info, pose["width"])):
        if i >= i0 - 1:
            frames[i] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if i >= i1:
            break
    top, _ = club_top(frames, landmarks(pose), i0, i1, fps)
    return top


def analyse(info: video.VideoInfo, pose: dict, impact_override: int | None = None,
            height_cm: float | None = None, top_override: int | None = None) -> FaceOnTrack:
    fps = info.fps_float
    w, h = pose["width"], pose["height"]
    if not pose.get("lm"):
        raise RuntimeError("the pose cache is from an older version; delete SWING.pose.json and rerun")
    F = lambda k: _fill(_series(pose, k), w, h)  # noqa: E731
    head = (F(L_EAR) + F(R_EAR)) / 2
    wrist = _fill(pose["wrist"], w, h)

    # Events: first from the hands alone, then refined with the ball.
    top, impact, est = _events(wrist, fps, impact_override)
    address, _ = _address(wrist, head, top, fps, h)
    tee = None
    ball_gone = False
    if impact_override is None:
        found = find_ball(info, pose, address, top)
        if found is not None:
            tee, imp = found
            if top < imp <= top + int(1.0 * fps):
                top, impact, est = _events(wrist, fps, imp)
                address, _ = _address(wrist, head, top, fps, h)
                ball_gone = True
    impact_t = impact - 0.5 if ball_gone and impact > 0 else float(impact)

    # The hands' top found address and the ball; the tempo's top is where the club turns around.
    hand_top, top_src = top, "hands"
    if top_override is not None:
        if not address < top_override < impact:
            raise ValueError(f"--top-frame {top_override} must be between address (f{address}) "
                             f"and impact (f{impact})")
        top, top_src = top_override, "manual"
    else:
        ct = _club_top(info, pose, hand_top, impact, fps)
        if ct is not None and address < ct < impact:
            top, top_src = ct, "club"

    target = -1.0 if wrist[top, 0] > wrist[address, 0] else 1.0
    k = max(1, round(0.05 * fps)) | 1
    lead_hip, trail_hip = _lead_trail(F(L_HIP), F(R_HIP), target)
    lead_sh, trail_sh = _lead_trail(F(L_SH), F(R_SH), target)
    s = {"head": head,
         "lead_hip": _smooth(lead_hip, k), "trail_hip": _smooth(trail_hip, k),
         "lead_sh": _smooth(lead_sh, k), "trail_sh": _smooth(trail_sh, k)}
    s["pelvis"] = (s["lead_hip"] + s["trail_hip"]) / 2
    s["mid_sh"] = (s["lead_sh"] + s["trail_sh"]) / 2

    win = max(3, round(0.2 * fps))
    a0 = max(0, address - win + 1)
    ref = {name: np.median(arr[a0:address + 1], axis=0) for name, arr in s.items()}
    heels = np.maximum(F(L_HEEL)[:, 1], F(R_HEEL)[:, 1])
    heel_y = float(np.median(heels[a0:address + 1]))

    # Scale. Ear-to-planted-heel height standing in the finish (the trail heel is up on its toe there).
    end = min(len(head), impact + int(1.5 * fps) + 1)
    span = float(np.percentile(heels[impact:end] - head[impact:end, 1], 90)) if end > impact else None
    mm_per_px, src = None, ""
    ball_mm = None
    if tee is not None:
        d = _ball_diam(info, tee, top)
        if d:
            ball_mm = BALL_MM / (d * w)
    implied = span * ball_mm / 10 / EAR_TO_HEEL if (ball_mm and span) else None
    if height_cm and span:
        mm_per_px, src = EAR_TO_HEEL * height_cm * 10 / span, "height"
    elif ball_mm and implied and 140 <= implied <= 220:
        # With the camera close to the ball, its scale can be off by ~2x at the body; only use it
        # when the height it implies is at least humanly plausible.
        mm_per_px, src = ball_mm, "ball"

    return FaceOnTrack(s=s, ref=ref, px_w=w, px_h=h, fps=fps, mm_per_px=mm_per_px, scale_src=src,
                       target=target, address=address, top=top, impact=impact, impact_t=impact_t,
                       impact_estimated=est, tee=tee, heel_y=heel_y, implied_height_cm=implied,
                       hand_top=hand_top, top_src=top_src)


def report(t: FaceOnTrack, log=print) -> None:
    u = t.unit
    side = "right" if t.target > 0 else "left"
    when = f"between f{t.impact - 1} and f{t.impact}" if t.impact_t != t.impact else f"f{t.impact}"
    log(f"face-on: target is screen-{side}; address f{t.address}, top f{t.top}, impact {when}")
    if t.top_src == "club":
        log(f"  top: the club stops going back at f{t.top} (hands highest at f{t.hand_top})")
    elif t.top_src == "manual":
        log(f"  top: set by --top-frame (hands highest at f{t.hand_top})")
    else:
        log("  top: from the hands' highest point (club reversal not clear; --top-frame N to set it)")
    log(f"  tempo: backswing {t.backswing_s:.2f} s, downswing {t.downswing_s:.2f} s, "
          f"ratio {t.tempo_ratio:.1f}:1 (common reference ~{TEMPO_REF:.0f}:1)")
    log(f"  {'':16}{'address':>9}{'top':>9}{'impact':>9}   (+ = toward target)")
    rows = [("pelvis shift", lambda k: t.dx("pelvis", k), u),
            ("trail hip", lambda k: t.dx("trail_hip", k), u),
            ("lead hip", lambda k: t.dx("lead_hip", k), u),
            ("head lateral", lambda k: t.dx("head", k), u),
            ("head up/down", t.head_dy, u),
            ("spine tilt", t.spine_tilt, "deg"),
            ("shoulder tilt", t.shoulder_tilt, "deg"),
            ("hip tilt", t.hip_tilt, "deg")]
    for name, f, unit in rows:
        vals = "".join(f"{f(k):+9.1f}" for k in t.keyframes.values())
        log(f"  {name:16}{vals}  {unit}")
    if t.scale_src == "height":
        msg = "scale: from your height (--height-cm or the config file)"
        if t.implied_height_cm:
            msg += f" (the ball's size would imply {t.implied_height_cm:.0f} cm; it reads low face-on)"
        log("  " + msg)
    elif t.scale_src == "ball":
        log(f"  WARNING: scale from the ball, which sits closer to the camera than you face-on, so cm read "
              f"low (implies you are ~{t.implied_height_cm:.0f} cm tall). Pass --height-cm for accurate cm.")
    else:
        why = (f"the ball's size implies you are ~{t.implied_height_cm:.0f} cm tall (camera too close to the "
               f"ball for its scale to hold at your body)" if t.implied_height_cm else "no usable ball")
        log(f"  WARNING: {why}, so movement is in pixels. Pass --height-cm for cm.")
    if t.impact_estimated:
        log("  WARNING: ball not found; impact estimated from the hands (often 1-2 frames early). "
              "Pass --impact-frame N to set it.")

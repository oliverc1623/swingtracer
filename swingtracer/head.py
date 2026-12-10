"""Head movement through the swing, measured from pose landmarks.

The head point is the midpoint of the two ears. The ears sit close to the
head's pivot, so looking down or turning the head barely moves them, which is
not true of the nose or the top of the hair. Movement is reported relative to
address, in cm: "up" (+ is higher) and "toward the ball" (+ is closer).

Scale comes from the golf ball's on-screen diameter (42.67 mm) when the clip has
a ball. Without one it comes from --height-cm (ear-to-heel height at the finish).
The ball and the golfer stand at about the same distance from a down-the-line
camera, so the ball's scale also holds at the head.

Pose landmarks are cached in the sidecar under "pose", because running the model
takes ~30 s per clip.
"""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import video

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task")
MODEL_PATH = Path(os.environ.get("TRACER_POSE_MODEL",
                                 Path.home() / ".cache" / "tracer" / "pose_landmarker_heavy.task"))
POSE_W = 720  # width pose runs at; the model works on a ~256 px crop of the person anyway
BALL_MM = 42.67
EAR_TO_HEEL = 0.87  # standing ear-to-heel height as a fraction of a person's height

# MediaPipe pose landmark indices.
L_EAR, R_EAR, L_WRIST, R_WRIST, L_HEEL, R_HEEL = 7, 8, 15, 16, 29, 30


def _ensure_model() -> Path:
    if MODEL_PATH.exists():
        return MODEL_PATH
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading the pose model (~30 MB) to {MODEL_PATH} ...")
    tmp = MODEL_PATH.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    tmp.replace(MODEL_PATH)
    return MODEL_PATH


def _mid(lm, a: int, b: int, min_vis: float = 0.5) -> list[float]:
    """Midpoint of two landmarks, or just the confident one when only one is."""
    pts = [lm[k] for k in (a, b) if (lm[k].visibility or 0) >= min_vis] or [lm[a], lm[b]]
    return [round(float(np.mean([p.x for p in pts])), 5), round(float(np.mean([p.y for p in pts])), 5)]


@contextlib.contextmanager
def _quiet_stderr():
    """MediaPipe's C++ code logs straight to fd 2 (dozens of lines per run); hide it unless we fail."""
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile() as tmp:
        os.dup2(tmp.fileno(), 2)
        try:
            yield
        except BaseException:
            os.dup2(saved, 2)
            tmp.seek(0)
            sys.stderr.write(tmp.read().decode(errors="replace")[-4000:])
            raise
        finally:
            os.dup2(saved, 2)
            os.close(saved)


def _all(lm) -> list[list[float]]:
    """All 33 landmarks as [x, y, visibility], rounded (for --club's body mask and plane lines)."""
    return [[round(float(p.x), 5), round(float(p.y), 5), round(float(p.visibility or 0), 3)] for p in lm]


def load_pose(info: video.VideoInfo, src: Path, log=print) -> dict:
    """Pose landmarks for the clip, from SWING.pose.json or by running the model (cached after)."""
    import json
    import time

    cache = src.with_name(src.stem + ".pose.json")
    pose = json.loads(cache.read_text()) if cache.exists() else None
    if pose is not None and (pose.get("model") != MODEL_PATH.stem or pose.get("version", 1) < POSE_VERSION):
        pose = None
    if pose is None:
        t = time.time()
        log("running the pose model on every frame (once per clip) ...")
        pose = run_pose(info)
        cache.write_text(json.dumps(pose, separators=(",", ":")))
        log(f"  {len(pose['ear'])} frames in {time.time() - t:.1f}s, saved {cache.name}")
    else:
        log(f"using cached pose from {cache.name}")
    return pose


POSE_VERSION = 2  # 2: also stores all landmarks ("lm")


def run_pose(info: video.VideoInfo) -> dict:
    """Pose on every frame -> per-frame ear, wrist and heel midpoints (fractions of the frame),
    plus all landmarks under "lm"."""
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
    except ImportError:
        raise RuntimeError("--head needs mediapipe and pillow; run with the project venv "
                           "(.venv/bin/python -m swingtracer ...) or pip install -e '.[pose]'") from None
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(_ensure_model())),
        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    ear, wrist, heel, lms = [], [], [], []
    w = h = 0
    with _quiet_stderr(), vision.PoseLandmarker.create_from_options(opts) as lmk:
        for i, f in enumerate(video.read_frames(info, POSE_W)):
            h, w = f.shape[:2]
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f[..., ::-1]))
            r = lmk.detect_for_video(img, round(i * 1000 / info.fps_float))
            if not r.pose_landmarks:
                ear.append(None), wrist.append(None), heel.append(None), lms.append(None)
                continue
            p = r.pose_landmarks[0]
            ear.append(_mid(p, L_EAR, R_EAR))
            wrist.append(_mid(p, L_WRIST, R_WRIST, 0.0))
            heel.append(_mid(p, L_HEEL, R_HEEL, 0.0))
            lms.append(_all(p))
    return {"model": MODEL_PATH.stem, "version": POSE_VERSION, "width": w, "height": h,
            "ear": ear, "wrist": wrist, "heel": heel, "lm": lms}


def _fill(series: list, w: int, h: int) -> np.ndarray:
    """List of [x, y] fractions (None where pose was lost) -> (n, 2) px, gaps interpolated."""
    n = len(series)
    ok = np.array([p is not None for p in series])
    if not ok.any():
        raise RuntimeError("pose model found no person in the clip")
    out = np.zeros((n, 2))
    idx = np.arange(n)
    pts = np.array([p for p in series if p is not None]) * [w, h]
    for k in range(2):
        out[:, k] = np.interp(idx, idx[ok], pts[:, k])
    return out


@dataclass
class HeadTrack:
    head: np.ndarray  # (n, 2) ear midpoint per frame, pose px
    ref: np.ndarray  # (2,) head at address, pose px
    px_w: int  # width of the frame the px above are measured in
    mm_per_px: float | None
    scale_src: str  # "ball", "height" or "" (no scale: report px)
    toward: float  # +1 if the ball is toward +x of the head, else -1
    address: int
    top: int
    impact: int  # first frame at/after impact
    low: int  # lowest head point between top and impact
    impact_estimated: bool
    # Impact time in frames. A detected impact frame is the first frame with the
    # ball gone, so the strike happened somewhere in (impact - 1, impact]: use
    # the midpoint. Otherwise this equals impact.
    impact_t: float

    @property
    def unit(self) -> str:
        return "cm" if self.mm_per_px else "px"

    def _conv(self, d_px: float) -> float:
        return d_px * self.mm_per_px / 10 if self.mm_per_px else d_px

    def _i(self, i: int) -> int:
        return min(max(i, 0), len(self.head) - 1)

    def up(self, i: int) -> float:
        """Head height vs address (+ = higher)."""
        return self._conv(self.ref[1] - self.head[self._i(i), 1])

    def fwd(self, i: int) -> float:
        """Head movement toward the ball vs address (+ = closer to the ball)."""
        return self._conv((self.head[self._i(i), 0] - self.ref[0]) * self.toward)

    def _at(self, t: float) -> np.ndarray:
        """Head position (pose px) at fractional frame t, linearly interpolated."""
        a = self._i(int(np.floor(t)))
        b = self._i(a + 1)
        return self.head[a] + (self.head[b] - self.head[a]) * (t - np.floor(t))

    def up_at(self, t: float) -> float:
        return self._conv(self.ref[1] - self._at(t)[1])

    def fwd_at(self, t: float) -> float:
        return self._conv((self._at(t)[0] - self.ref[0]) * self.toward)

    @property
    def impact_uncertainty(self) -> float:
        """Half the head's up/down change across the frame gap that contains the strike."""
        if self.impact_t == self.impact:
            return 0.0
        return abs(self.up(self.impact) - self.up(self.impact - 1)) / 2

    def point(self, i: int, W: int) -> np.ndarray:
        """Head position in an output frame of width W."""
        return self.head[self._i(i)] * W / self.px_w

    def point_at(self, t: float, W: int) -> np.ndarray:
        return self._at(t) * W / self.px_w

    def ref_point(self, W: int) -> np.ndarray:
        return self.ref * W / self.px_w


def _events(wrist: np.ndarray, fps: float, impact: int | None) -> tuple[int, int, bool]:
    """(top, impact, impact_estimated) from the hands' path.

    Without a ball-detected impact, impact is estimated as the hands' lowest
    point after the top, which can be a frame or two early.
    """
    n, wy = len(wrist), wrist[:, 1]
    if impact is not None:
        lo = max(0, impact - int(2.5 * fps))
        top = lo + int(np.argmin(wy[lo:impact])) if impact > lo else 0
        return top, impact, False
    # The hands drop fastest in the downswing, so find that, then the top before
    # it and the hands' low point after it. (The finish can be higher than the
    # top, so "highest hands in the clip" is not the top. Total speed isn't
    # used either: wrists that leave the frame at the top make the landmark
    # jump, but that jump isn't a sustained drop.)
    drop = np.convolve(np.r_[0.0, np.diff(wy)].clip(min=0), np.ones(3), "same")
    peak = int(np.argmax(drop))
    lo = max(0, peak - int(1.5 * fps))
    top = lo + int(np.argmin(wy[lo:peak + 1]))
    hi = min(n, peak + int(0.25 * fps) + 1)
    return top, peak + int(np.argmax(wy[peak:hi])), True


def _address(wrist: np.ndarray, head: np.ndarray, top: int, fps: float, h: int) -> tuple[int, np.ndarray]:
    """Last still moment before the backswing, and the head's position there."""
    k = max(3, round(0.2 * fps))
    speed = np.r_[np.hypot(*np.diff(wrist, axis=0).T), 0.0] * fps / h  # frame heights per second
    still = speed < 0.05
    for i in range(top - 1, k - 2, -1):
        if still[i - k + 1:i + 1].all():
            return i, np.median(head[i - k + 1:i + 1], axis=0)
    # Never fully still (a waggle, or a jittery wrist landmark in harsh light): take the quietest spell.
    ends = range(k - 1, top)
    if not ends:
        return 0, head[0].copy()
    i = min(ends, key=lambda e: speed[e - k + 1:e + 1].max())
    return i, np.median(head[i - k + 1:i + 1], axis=0)


def measure_ball(info: video.VideoInfo, tee: tuple[float, float], frame_idx: int) -> float | None:
    """Ball diameter as a fraction of frame width, measured at frame_idx (club away from the ball).

    Segments whatever differs from the surrounding mat colour at the tee
    point and takes the widest row of that blob: the tee under the ball is
    narrower, so the widest row is the ball's diameter. In direct sun the mat
    is textured (so the threshold rises with its own variation) and the ball
    casts a near-black shadow that touches it (so very dark pixels are left out).
    """
    W = min(info.width, 1440)
    frame = None
    for i, f in enumerate(video.read_frames(info, W)):
        if i == frame_idx:
            frame = f
            break
    if frame is None:
        return None
    h, w = frame.shape[:2]
    cx, cy = int(tee[0] * w), int(tee[1] * h)
    R = max(12, int(0.035 * w))
    x0, y0 = max(cx - R, 0), max(cy - R, 0)
    roi = cv2.GaussianBlur(frame[y0:cy + R, x0:cx + R], (0, 0), 1.0)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([lab[:3].reshape(-1, 3), lab[-3:].reshape(-1, 3),
                             lab[:, :3].reshape(-1, 3), lab[:, -3:].reshape(-1, 3)])
    bg = np.median(border, 0)
    thresh = max(25.0, 2.5 * float(np.median(np.linalg.norm(border - bg, axis=1))))
    mask = (np.linalg.norm(lab - bg, axis=2) > thresh) & (lab[:, :, 0] >= 0.5 * bg[0])
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, st, cen = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    # The blob at the tee point (nearest pixel, not centroid: a tee or leftover shadow shifts the centroid).
    ys, xs = np.nonzero(lbl)
    d = np.hypot(xs - (cx - x0), ys - (cy - y0))
    j = int(np.argmin(d))
    if d[j] > 0.015 * w:
        return None
    diam = int((lbl == lbl[ys[j], xs[j]]).sum(axis=1).max())
    if not 0.006 * w <= diam <= 0.04 * w:  # implausible: probably merged with the club or a shadow
        return None
    return diam / w


def analyse(pose: dict, fps: float, impact: int | None, tee: tuple[float, float] | None,
            ball_diam: float | None, height_cm: float | None, impact_is_ball_gone: bool = False) -> HeadTrack:
    """impact_is_ball_gone: `impact` is the first frame with the ball gone (from
    ball detection), so the strike happened in the gap before it."""
    w, h = pose["width"], pose["height"]
    head = _fill(pose["ear"], w, h)
    wrist = _fill(pose["wrist"], w, h)
    top, impact, est = _events(wrist, fps, impact)
    address, ref = _address(wrist, head, top, fps, h)
    low = top + int(np.argmax(head[top:impact + 1, 1]))

    mm_per_px, src = None, ""
    if height_cm:  # the golfer's own size is the scale at the golfer's distance from the camera
        mm_per_px, src = EAR_TO_HEEL * height_cm * 10 / _finish_span(pose, head, impact, fps), "height"
    elif ball_diam:
        mm_per_px, src = BALL_MM / (ball_diam * w), "ball"

    side = (tee[0] * w if tee else wrist[address, 0]) - ref[0]
    return HeadTrack(head=head, ref=ref, px_w=w, mm_per_px=mm_per_px, scale_src=src,
                     toward=1.0 if side >= 0 else -1.0, address=address, top=top, impact=impact,
                     low=low, impact_estimated=est,
                     impact_t=impact - 0.5 if impact_is_ball_gone and not est and impact > 0 else float(impact))


def _finish_span(pose: dict, head: np.ndarray, impact: int, fps: float) -> float:
    """Ear-to-heel height (pose px) standing tall in the finish.

    Only the 1.5 s after impact: later the golfer may walk toward the camera
    and look bigger.
    """
    heel = _fill(pose["heel"], pose["width"], pose["height"])
    end = min(len(head), impact + int(1.5 * fps) + 1)
    return float(np.percentile(heel[impact:end, 1] - head[impact:end, 1], 90))


def implied_height_cm(pose: dict, track: HeadTrack, fps: float) -> float | None:
    """Golfer height implied by the ball scale: a sanity check printed for the user."""
    if not track.mm_per_px:
        return None
    return _finish_span(pose, track.head, track.impact, fps) * track.mm_per_px / 10 / EAR_TO_HEEL

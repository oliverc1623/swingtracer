"""swingtracer SWING.mp4 [-o OUT.mp4] [options]   (or: python -m swingtracer ...)

First run: detects the ball/impact/early flight, opens the picker for you to
click apex and landing, saves SWING.tracer.json, renders. Later runs reuse
the sidecar (use --repick to click again, or edit --flight-time/--color freely).

--head adds a live head-movement overlay (height vs address, in cm) and a
slow-motion replay of the downswing. It needs mediapipe + pillow (the project
.venv has them) and caches pose landmarks in SWING.pose.json.
--no-trace skips the ball tracer (e.g. for practice swings without a ball).

--club tracks the club shaft and clubhead (cached in SWING.club.json) and draws
the clubhead trace against the down-the-line swing-plane lines, with a panel of
checkpoint readouts (P2, P3, P5, P6), and saves a one-frame SWING_plane.jpg.
--fix-club opens a window to click the clubhead where the tracker got it wrong.

--faceon is for clips filmed facing the golfer (not down the line). It draws
sway lines at the trail hip, lead hip and head, the pelvis path (weight shift),
live spine/shoulder/hip lines with angles, a stats panel and a tempo bar, adds
the slow-mo replay, and saves a three-panel SWING_faceon.jpg (address | top |
impact). Pass --height-cm for cm: face-on the ball is nearer the camera than
you are, so its size can't set the scale at your body.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import detect, render, video
from .trajectory import build_flight

ANALYSIS_W = 720
ANALYSIS_BUDGET = 1_500_000_000  # bytes of decoded analysis frames held in memory


def sidecar_path(src: Path) -> Path:
    return src.with_name(src.stem + ".tracer.json")


def _norm(p, W, H):
    return [p[0] / W, p[1] / H]


def _fraction_pair(s: str) -> tuple[float, float]:
    try:
        x, y = (float(v) for v in s.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected X,Y like 0.55,0.24, got {s!r}") from None
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise argparse.ArgumentTypeError(f"{s!r}: X and Y are fractions of the frame, 0..1")
    return x, y


def analysis_stride(info: video.VideoInfo) -> int:
    """Decode every n-th frame for detection when the whole clip wouldn't fit the budget.

    Long or high-fps (slow-mo) clips would otherwise need many GB. A 240 fps
    clip strided by 4 is still an effective 60 fps - plenty to see the ball leave.
    """
    aw, ah = video.scaled_size(info, ANALYSIS_W)
    n = info.nb_frames or math.ceil(info.duration * info.fps_float) or 1
    return max(1, math.ceil(n * aw * ah * 3 / ANALYSIS_BUDGET))


def analyse_and_pick(info: video.VideoInfo, args) -> dict | None:
    t = time.time()
    stride = analysis_stride(info)
    frames = list(video.read_frames(info, ANALYSIS_W, stride=stride))
    aw, ah = frames[0].shape[1], frames[0].shape[0]
    det = detect.detect(frames, info.fps_float / stride)
    print(f"analysed {len(frames)} frames{f' (every {stride}th)' if stride > 1 else ''} "
          f"in {time.time() - t:.1f}s: ball={det.ball and tuple(round(v) for v in det.ball)} "
          f"impact={det.impact_frame and det.impact_frame * stride} tracked={len(det.flight)} frames")
    for n in det.notes:
        print("  note:", n)

    if args.points:
        if det.ball is None or det.impact_frame is None:
            sys.exit("auto-detection failed; run without --points to use the picker")
        pts = [(x * aw, y * ah) for x, y in args.points]
        geo = {"tee": det.ball, "points": pts, "tracked": det.flight, "impact": det.impact_frame}
    else:
        from .pick import pick  # imports GUI only when needed
        geo = pick(frames, det.ball, det.ball_radius, det.impact_frame, det.flight,
                   info.fps_float / stride, args.flight_time, smooth=args.smooth)
        if geo is None:
            return None
    # Analysis frame i is source frame i*stride.
    return {
        "version": 1,
        "source": Path(info.path).name,
        "impact_frame": int(geo["impact"]) * stride,
        "tee": _norm(geo["tee"], aw, ah),
        "tracked": [[int(f) * stride, *_norm((x, y), aw, ah)] for f, x, y in geo["tracked"]],
        "points": [_norm(p, aw, ah) for p in geo["points"]],
    }


def auto_detect(info: video.VideoInfo) -> dict:
    """Ball and impact from detection alone (no picker), for --no-trace runs without a sidecar."""
    stride = analysis_stride(info)
    frames = list(video.read_frames(info, ANALYSIS_W, stride=stride))
    det = detect.detect(frames, info.fps_float / stride)
    aw, ah = frames[0].shape[1], frames[0].shape[0]
    out = {}
    if det.ball is not None:
        out["tee"] = _norm(det.ball, aw, ah)
    if det.impact_frame is not None:
        out["impact_frame"] = int(det.impact_frame) * stride
    return out


def club_track(info: video.VideoInfo, src: Path, args, geo: dict):
    """Shaft + clubhead track for --club (cached in SWING.club.json) and the plane report."""
    from . import club, head

    impact = args.impact_frame if args.impact_frame is not None else geo.get("impact_frame")
    tee = geo.get("tee")
    if tee is None or impact is None:
        raise RuntimeError("--club needs the ball position and the impact frame: run without --no-trace once "
                           "to pick them (or pass --impact-frame N)")
    pose = head.load_pose(info, src)
    if not pose.get("lm"):
        raise RuntimeError(f"{src.stem}.pose.json is from an older version; delete it and rerun")
    fps = info.fps_float
    ball_gone = args.impact_frame is None
    ev = head.analyse(pose, fps, impact, tee, None, None, impact_is_ball_gone=ball_gone)

    ct, overrides = club.load(src)
    stale = ct is None or (ct.address, ct.top, ct.impact) != (ev.address, ev.top, ev.impact)
    if args.fix_club or args.retrack_club or stale:
        ball = head.measure_ball(info, tee, ev.top)
        mm = head.BALL_MM / (ball * pose["width"]) if ball else None
        if mm is None:
            print("  note: couldn't measure the ball, so plane distances are in pixels")

        def run_track(ov):
            t = time.time()
            print("tracking the club (shaft + clubhead) ...")
            out = club.track(info, pose, tee, ev.address, ev.top, ev.impact, ev.impact_t, ev.toward, mm,
                             overrides=ov)
            print(f"  done in {time.time() - t:.1f}s")
            return out

        ct = run_track(overrides) if (stale or args.retrack_club or ct is None) else ct
        if args.fix_club:
            from .pick_club import pick_club  # GUI only when needed
            frames = []
            for i, f in enumerate(video.read_frames(info, pose["width"])):
                if i > ct.impact:
                    break
                frames.append(f)
            new = pick_club(frames, ct, overrides)
            if new is None:
                sys.exit("aborted")
            overrides = new
            ct = run_track(overrides)
        club.save(src, ct, overrides)
        print(f"saved {club.cache_path(src).name}")
    else:
        print(f"using saved club track from {club.cache_path(src).name} (--retrack-club to redo, "
              f"--fix-club to correct frames)")
    club.report(ct)
    return ct


def faceon_track(info: video.VideoInfo, src: Path, args):
    """Face-on body analysis for --faceon (finds the ball and impact itself)."""
    from . import faceon, head

    pose = head.load_pose(info, src)
    t = faceon.analyse(info, pose, impact_override=args.impact_frame, height_cm=args.height_cm,
                       top_override=args.top_frame)
    faceon.report(t)
    return t


def head_track(info: video.VideoInfo, src: Path, args, geo: dict):
    from . import head  # imports mediapipe only when --head is used

    pose = head.load_pose(info, src)
    fps = info.fps_float
    impact = args.impact_frame if args.impact_frame is not None else geo.get("impact_frame")
    tee = geo.get("tee")
    ball_gone = args.impact_frame is None and impact is not None
    track = head.analyse(pose, fps, impact, tee, None, None)
    ball = head.measure_ball(info, tee, track.top) if tee else None
    track = head.analyse(pose, fps, impact, tee, ball, args.height_cm, impact_is_ball_gone=ball_gone)

    u = track.unit
    when = (f"between f{track.impact - 1} and f{track.impact}" if track.impact_t != track.impact
            else f"f{track.impact}")
    print(f"head: address f{track.address}, top f{track.top}, lowest f{track.low}, impact {when}")
    imp = f"{track.up_at(track.impact_t):+.1f} {u}"
    if track.impact_uncertainty:
        imp += (f" (+/-{track.impact_uncertainty:.1f}: {track.up(track.impact - 1):+.1f} -> "
                f"{track.up(track.impact):+.1f} across that frame gap; a faster frame rate narrows it)")
    print(f"  up/down vs address: lowest in downswing {track.up(track.low):+.1f} {u}, at impact {imp}")
    print(f"  toward ball at impact {track.fwd_at(track.impact_t):+.1f} {u}")
    if track.scale_src == "ball":
        h = head.implied_height_cm(pose, track, fps)
        print(f"  scale: ball is {ball * info.width:.0f} px across in the source; implies you are ~{h:.0f} cm "
              f"tall (if that's far off, so are the cm)")
    elif track.scale_src == "height":
        print(f"  scale: from --height-cm {args.height_cm:g}")
    else:
        print("  note: no ball found and no --height-cm, so movement is in pixels")
    if track.impact_estimated:
        print("  WARNING: impact frame estimated from the hands (often 1-2 frames early, and the head moves "
              "several cm per frame there). Pass --impact-frame N to set it.")
    return track


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="swingtracer",
                                 description="Golf swing video analysis: ball tracer, head/club overlays "
                                             "(down the line) and face-on body analysis.")
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--repick", action="store_true", help="ignore the saved sidecar and pick again")
    ap.add_argument("--points", nargs="+", metavar="X,Y", type=_fraction_pair,
                    help="skip the picker: apex/landing as fractions of width,height (e.g. 0.55,0.24 0.51,0.49)")
    ap.add_argument("--color", default="red", choices=sorted(render.COLORS))
    ap.add_argument("--flight-time", type=float, default=6.0,
                    help="seconds from impact to landing; sets the tracer's pace (real drives hang ~5-7 s)")
    ap.add_argument("--apex-at", type=float, default=0.3,
                    help="fraction of the flight time at which the tracer peaks on screen "
                         "(down-the-line, the on-screen peak comes early: ~0.25-0.35)")
    ap.add_argument("--smooth", type=float, default=1.0,
                    help="how much to round off tight turns (0 = pass exactly through every point; 2-3 = rounder)")
    ap.add_argument("--tail", type=float, default=0.0,
                    help="comet mode: show only the last FRACTION of the flight path, fading out behind "
                         "the head (e.g. 0.25); 0 = solid line")
    ap.add_argument("--hold", type=float, default=1.5,
                    help="seconds to hold the finished tracer (comet mode: the tail slides into the landing)")
    ap.add_argument("--keep-length", action="store_true",
                    help="end the output where the source clip ends instead of freezing the last frame "
                         "until the ball lands (the tracer is cut off mid-flight)")
    ap.add_argument("--head", action="store_true",
                    help="overlay live head movement vs address (cm) and add a slow-mo replay")
    ap.add_argument("--club", action="store_true",
                    help="track the shaft and clubhead: draw the clubhead trace, the swing-plane lines and a "
                         "checkpoint panel, and save SWING_plane.jpg")
    ap.add_argument("--fix-club", action="store_true",
                    help="open a window to click the clubhead on frames the club tracker got wrong")
    ap.add_argument("--retrack-club", action="store_true", help="ignore SWING.club.json and track again")
    ap.add_argument("--faceon", action="store_true",
                    help="face-on clip: sway lines, pelvis path, spine/shoulder/hip angles, tempo bar, and a "
                         "three-panel SWING_faceon.jpg (no ball tracer; use --height-cm for cm)")
    ap.add_argument("--shorts", action="store_true",
                    help="with --faceon on a landscape clip: render a 1080x1920 (9:16) version for YouTube "
                         "Shorts / Reels, with the panels above and below a square crop of the golfer")
    ap.add_argument("--no-trace", action="store_true", help="skip the ball tracer (use with --head or --club)")
    ap.add_argument("--height-cm", type=float,
                    help="your height; sets the cm scale (otherwise it comes from the ball's size, which reads "
                         "low when the ball is nearer the camera than you are)")
    ap.add_argument("--impact-frame", type=int, help="override the impact frame used by --head")
    ap.add_argument("--top-frame", type=int,
                    help="with --faceon: override the top of the backswing (normally where the club turns around)")
    ap.add_argument("--replay-speed", type=float, default=0.25,
                    help="speed of the --head slow-mo replay (0 = no replay)")
    ap.add_argument("--width", type=int, help="output width in px (default: source width)")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--preset", default="fast")
    args = ap.parse_args(argv)
    if args.points is not None and len(args.points) < 2:
        ap.error("--points needs at least two points (apex and landing)")
    if not 0.05 <= args.apex_at <= 0.95:
        ap.error("--apex-at must be between 0.05 and 0.95")
    if not 0 <= args.tail < 1:
        ap.error("--tail must be in [0, 1)")
    if args.smooth < 0:
        ap.error("--smooth must be >= 0")
    if args.flight_time <= 0:
        ap.error("--flight-time must be positive")
    if args.width is not None and args.width < 2:
        ap.error("--width must be at least 2")
    if args.fix_club or args.retrack_club:
        args.club = True
    if args.faceon:
        if args.head or args.club:
            ap.error("--faceon can't be combined with --head or --club (those are for down-the-line clips)")
        args.no_trace = True
    if args.top_frame is not None and not args.faceon:
        ap.error("--top-frame only works with --faceon")
    if args.shorts and not args.faceon:
        ap.error("--shorts only works with --faceon")
    if args.no_trace and not (args.head or args.club or args.faceon):
        ap.error("--no-trace leaves nothing to draw without --head or --club")
    if not 0 <= args.replay_speed < 1:
        ap.error("--replay-speed must be in [0, 1)")
    if args.height_cm is not None and not 100 <= args.height_cm <= 230:
        ap.error("--height-cm should be your height in cm, e.g. 178")
    try:
        run(args)
    except (RuntimeError, ValueError) as e:
        sys.exit(f"error: {e}")


def run(args) -> None:

    src = Path(args.input)
    suffix = "_faceon_shorts.mp4" if args.shorts else "_faceon.mp4" if args.faceon else "_analysis.mp4" if args.head or args.club else "_traced.mp4"
    out = Path(args.output) if args.output else src.with_name(src.stem + suffix)
    info = video.probe(str(src))
    print(f"{src.name}: {info.width}x{info.height} @ {info.fps_float:.2f} fps, "
          f"{info.duration:.2f}s, {'HDR->SDR' if info.hdr else 'SDR'}, rotation {info.rotation}")

    side = sidecar_path(src)
    if args.faceon:
        geo = {}  # the DTL ball detector doesn't work face-on; faceon.analyse finds the ball itself
    elif args.no_trace:
        geo = json.loads(side.read_text()) if side.exists() else auto_detect(info)
    elif side.exists() and not args.repick and not args.points:
        geo = json.loads(side.read_text())
        print(f"using saved points from {side.name} (--repick to change)")
    else:
        geo = analyse_and_pick(info, args)
        if geo is None:
            sys.exit("aborted")
        side.write_text(json.dumps(geo, indent=2))
        print(f"saved {side.name}")

    W, H = video.scaled_size(info, args.width)
    P = lambda p: (p[0] * W, p[1] * H)  # noqa: E731
    fps = info.fps_float

    flight = None
    if not args.no_trace:
        flight = build_flight(P(geo["tee"]), [(f, *P((x, y))) for f, x, y in geo["tracked"]],
                              [P(p) for p in geo["points"]], geo["impact_frame"], fps, args.flight_time,
                              apex_frac=args.apex_at, smooth=args.smooth)
        style = render.Style.for_size(W, args.color)
        last_needed = 0 if args.keep_length else int(flight.end_frame + args.hold * fps) + 1
        tail_len = args.tail * flight.length
    else:
        last_needed = 0

    hud = None
    if args.head:
        try:
            import mediapipe  # noqa: F401
            from .hud import Hud
        except ImportError:
            raise RuntimeError("--head needs mediapipe and pillow. Use the project venv: "
                               ".venv/bin/python -m swingtracer ... (or pip install -e '.[pose]')") from None
        track = head_track(info, src, args, geo)
        hud = Hud(track, W, H, fps)

    chud = None
    if args.club:
        from .clubhud import ClubHud
        ct = club_track(info, src, args, geo)
        # With the head panel top-left, put this one at the bottom (over the mat), so the two
        # don't stack over the golfer or overlap side by side in a portrait frame.
        chud = ClubHud(ct, W, H, fps, corner="bottom" if hud is not None else "top")

    fhud = ft = None
    if args.faceon:
        try:
            import mediapipe  # noqa: F401
            from .faceonhud import FaceOnHud
        except ImportError:
            raise RuntimeError("--faceon needs mediapipe and pillow. Use the project venv: "
                               ".venv/bin/python -m swingtracer ... (or pip install -e '.[pose]')") from None
        ft = faceon_track(info, src, args)
        fhud = FaceOnHud(ft, W, H, fps, shorts=args.shorts)

    def tail_start(i: int, s: float) -> float | None:
        if not tail_len:
            return None
        if i <= flight.end_frame:
            return s - tail_len
        # Landed: the tail slides into the landing point over the hold.
        f = min(1.0, (i - flight.end_frame) / max(last_needed - 1 - flight.end_frame, 1))
        return flight.length - tail_len * (1 - f)

    def paint(img, i, replay=False):
        if flight is not None:
            s = flight.progress(i)
            img = render.draw(img, flight, s, style, head=i < flight.end_frame or bool(tail_len),
                              tail_start=tail_start(i, s))
        if fhud is not None:
            return fhud.draw(img, i, replay=replay)
        if chud is not None:
            img = chud.draw(img, i)
        if hud is not None:
            img = hud.draw(img, i, replay=replay)
        elif replay:
            img = chud.tag(img, "SLOW-MO REPLAY")
        return img

    # Frames kept (as JPEG, to bound memory) for the slow-mo replay: top -> just after impact.
    keep: dict[int, bytes] = {}
    r0 = r1 = -1
    ev = track if hud is not None else ct if chud is not None else ft
    if ev is not None and args.replay_speed > 0:
        r0 = max(0, ev.top - round(0.2 * fps))
        r1 = ev.impact + round(0.35 * fps)
    snap_base = None
    # --faceon still: the source frames at address, top and (just before) impact.
    snap_want = ({int(np.floor(v)): k for k, v in ft.keyframes.items()} if ft is not None else {})
    snap_frames: dict[str, np.ndarray] = {}

    t = time.time()
    out_size = fhud.out_size if fhud is not None else (W, H)
    writer = video.Writer(str(out), info, out_size, crf=args.crf, preset=args.preset)
    i, last = 0, None
    for frame in video.read_frames(info, W):
        if r0 <= i <= r1:
            keep[i] = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        if chud is not None and i == ct.address:
            snap_base = frame.copy()
        if i in snap_want:
            snap_frames[snap_want[i]] = frame.copy()
        writer.write(paint(frame, i))
        last, i = frame, i + 1
    n_src = i
    while i < last_needed:  # freeze the finish while the ball is still in the air
        writer.write(paint(last, i))
        i += 1
    n_replay = 0
    if keep:
        repeat = max(1, round(1 / args.replay_speed))
        for k in sorted(keep):
            f = cv2.imdecode(np.frombuffer(keep[k], np.uint8), cv2.IMREAD_COLOR)
            reps = repeat + (round(1.2 * fps) if k == ev.impact else 0)  # pause on impact
            img = paint(f, k, replay=True)
            for _ in range(reps):
                writer.write(img)
            n_replay += reps
    writer.close()
    if snap_base is not None:
        snap = src.with_name(src.stem + "_plane.jpg")
        cv2.imwrite(str(snap), chud.snapshot(snap_base), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"wrote {snap}")
    if fhud is not None and len(snap_frames) == 3:
        snap = src.with_name(src.stem + "_faceon.jpg")
        cv2.imwrite(str(snap), fhud.snapshot(snap_frames), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"wrote {snap}")
    print(f"wrote {out} ({i + n_replay} frames: {n_src} from source + {i - n_src} freeze"
          f"{f' + {n_replay} replay' if n_replay else ''}) in {time.time() - t:.1f}s")

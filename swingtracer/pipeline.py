"""The processing pipeline behind the CLI and the app: probe, analyse, render.

render(src, opts) runs whatever RenderOptions asks for and returns the files it wrote.
Anything interactive is a callback: pick_points (the ball tracer's apex/landing) and
pick_club (correcting the clubhead). The CLI passes the OpenCV windows; the app passes
points it collected in the browser, or none, in which case NeedsInput is raised.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import config, detect, render as trace_render, video, view as viewmod
from .options import RenderOptions
from .trajectory import build_flight

ANALYSIS_W = 720
ANALYSIS_BUDGET = 1_500_000_000  # bytes of decoded analysis frames held in memory
SHORTS = (1080, 1920)


class NeedsInput(RuntimeError):
    """A step needs clicks from the user and no picker was given."""


class Aborted(RuntimeError):
    """The user closed a picker without accepting."""


@dataclass
class Outputs:
    video: Path
    stills: list[Path] = field(default_factory=list)
    view: str = "dtl"
    tracks: dict = field(default_factory=dict)  # "head" / "club" / "faceon" -> analysis object
    tip: object | None = None  # coach.Tip
    report: dict = field(default_factory=dict)


def sidecar_path(src: Path) -> Path:
    return src.with_name(src.stem + ".tracer.json")


def _norm(p, W, H):
    return [p[0] / W, p[1] / H]



def analysis_stride(info: video.VideoInfo) -> int:
    """Decode every n-th frame for detection when the whole clip wouldn't fit the budget.

    Long or high-fps (slow-mo) clips would otherwise need many GB. A 240 fps
    clip strided by 4 is still an effective 60 fps - plenty to see the ball leave.
    """
    aw, ah = video.scaled_size(info, ANALYSIS_W)
    n = info.nb_frames or math.ceil(info.duration * info.fps_float) or 1
    return max(1, math.ceil(n * aw * ah * 3 / ANALYSIS_BUDGET))


def analyse_and_pick(info: video.VideoInfo, opts: RenderOptions, log, pick_points) -> dict:
    t = time.time()
    stride = analysis_stride(info)
    frames = list(video.read_frames(info, ANALYSIS_W, stride=stride))
    aw, ah = frames[0].shape[1], frames[0].shape[0]
    det = detect.detect(frames, info.fps_float / stride)
    log(f"analysed {len(frames)} frames{f' (every {stride}th)' if stride > 1 else ''} "
          f"in {time.time() - t:.1f}s: ball={det.ball and tuple(round(v) for v in det.ball)} "
          f"impact={det.impact_frame and det.impact_frame * stride} tracked={len(det.flight)} frames")
    for n in det.notes:
        log(f"  note: {n}")

    if opts.points:
        if det.ball is None or det.impact_frame is None:
            raise RuntimeError("auto-detection failed; pick the points instead of passing --points")
        pts = [(x * aw, y * ah) for x, y in opts.points]
        geo = {"tee": det.ball, "points": pts, "tracked": det.flight, "impact": det.impact_frame}
    else:
        if pick_points is None:
            raise NeedsInput("the ball tracer needs its apex and landing points (no picker available)")
        geo = pick_points(frames, det.ball, det.ball_radius, det.impact_frame, det.flight,
                   info.fps_float / stride, opts.flight_time, smooth=opts.smooth)
        if geo is None:
            raise Aborted("tracer picking cancelled")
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


def club_track(info: video.VideoInfo, src: Path, opts: RenderOptions, geo: dict, log, pick_club):
    """Shaft + clubhead track for --club (cached in SWING.club.json) and the plane report."""
    from . import club, head

    impact = opts.impact_frame if opts.impact_frame is not None else geo.get("impact_frame")
    tee = geo.get("tee")
    if tee is None or impact is None:
        raise RuntimeError("--club needs the ball position and the impact frame: run without --no-trace once "
                           "to pick them (or pass --impact-frame N)")
    pose = head.load_pose(info, src, log=log)
    if not pose.get("lm"):
        raise RuntimeError(f"{src.stem}.pose.json is from an older version; delete it and rerun")
    fps = info.fps_float
    ball_gone = opts.impact_frame is None
    ev = head.analyse(pose, fps, impact, tee, None, None, impact_is_ball_gone=ball_gone)

    ct, overrides = club.load(src)
    stale = ct is None or (ct.address, ct.top, ct.impact) != (ev.address, ev.top, ev.impact)
    if opts.fix_club or opts.retrack_club or stale:
        ball = head.measure_ball(info, tee, ev.top)
        mm = head.BALL_MM / (ball * pose["width"]) if ball else None
        if mm is None:
            log("  note: couldn't measure the ball, so plane distances are in pixels")

        def run_track(ov):
            t = time.time()
            log("tracking the club (shaft + clubhead) ...")
            out = club.track(info, pose, tee, ev.address, ev.top, ev.impact, ev.impact_t, ev.toward, mm,
                             overrides=ov)
            log(f"  done in {time.time() - t:.1f}s")
            return out

        ct = run_track(overrides) if (stale or opts.retrack_club or ct is None) else ct
        if opts.fix_club:
            if pick_club is None:
                raise NeedsInput("--fix-club needs a clubhead picker")
            frames = []
            for i, f in enumerate(video.read_frames(info, pose["width"])):
                if i > ct.impact:
                    break
                frames.append(f)
            new = pick_club(frames, ct, overrides)
            if new is None:
                raise Aborted("club fixing cancelled")
            overrides = new
            ct = run_track(overrides)
        club.save(src, ct, overrides)
        log(f"saved {club.cache_path(src).name}")
    else:
        log(f"using saved club track from {club.cache_path(src).name} (--retrack-club to redo, "
              f"--fix-club to correct frames)")
    club.report(ct, log=log)
    return ct


def faceon_track(info: video.VideoInfo, src: Path, opts: RenderOptions, log):
    """Face-on body analysis for --faceon (finds the ball and impact itself)."""
    from . import faceon, head

    pose = head.load_pose(info, src, log=log)
    t = faceon.analyse(info, pose, impact_override=opts.impact_frame, height_cm=opts.height_cm,
                       top_override=opts.top_frame)
    faceon.report(t, log=log)
    return t


def head_track(info: video.VideoInfo, src: Path, opts: RenderOptions, geo: dict, log):
    from . import head  # imports mediapipe only when --head is used

    pose = head.load_pose(info, src, log=log)
    fps = info.fps_float
    impact = opts.impact_frame if opts.impact_frame is not None else geo.get("impact_frame")
    tee = geo.get("tee")
    ball_gone = opts.impact_frame is None and impact is not None
    track = head.analyse(pose, fps, impact, tee, None, None)
    ball = head.measure_ball(info, tee, track.top) if tee else None
    track = head.analyse(pose, fps, impact, tee, ball, opts.height_cm, impact_is_ball_gone=ball_gone)

    u = track.unit
    when = (f"between f{track.impact - 1} and f{track.impact}" if track.impact_t != track.impact
            else f"f{track.impact}")
    log(f"head: address f{track.address}, top f{track.top}, lowest f{track.low}, impact {when}")
    imp = f"{track.up_at(track.impact_t):+.1f} {u}"
    if track.impact_uncertainty:
        imp += (f" (+/-{track.impact_uncertainty:.1f}: {track.up(track.impact - 1):+.1f} -> "
                f"{track.up(track.impact):+.1f} across that frame gap; a faster frame rate narrows it)")
    log(f"  up/down vs address: lowest in downswing {track.up(track.low):+.1f} {u}, at impact {imp}")
    log(f"  toward ball at impact {track.fwd_at(track.impact_t):+.1f} {u}")
    if track.scale_src == "ball":
        h = head.implied_height_cm(pose, track, fps)
        log(f"  scale: ball is {ball * info.width:.0f} px across in the source; implies you are ~{h:.0f} cm "
              f"tall (if that's far off, so are the cm)")
    elif track.scale_src == "height":
        log(f"  scale: from --height-cm {opts.height_cm:g}")
    else:
        log("  note: no ball found and no --height-cm, so movement is in pixels")
    if track.impact_estimated:
        log("  WARNING: impact frame estimated from the hands (often 1-2 frames early, and the head moves "
              "several cm per frame there). Pass --impact-frame N to set it.")
    return track


def resolve_view(src: Path, info: video.VideoInfo, opts: RenderOptions, log) -> str:
    """Decide face-on vs down the line, and turn on --faceon when the clip is face-on and no
    mode was asked for. Uses the pose (cached per clip); without mediapipe it assumes DTL."""
    if opts.faceon:
        return "faceon"
    if opts.view != "auto":
        if not opts.any_mode and opts.view == "faceon":
            opts.faceon = True
        return opts.view
    cache = src.with_name(src.stem + ".pose.json")
    if opts.any_mode and not cache.exists():
        return "dtl"  # a down-the-line mode was asked for; don't run the pose model just to check
    try:
        from . import head
        pose = head.load_pose(info, src, log=log)
    except (ImportError, RuntimeError):
        log("  note: no pose model available (pip install -e '.[pose]'), assuming down the line")
        return "dtl"
    v, score, sure = viewmod.classify(pose)
    msg = f"view: {'face-on' if v == 'faceon' else 'down the line'}"
    msg += f" (score {score:.2f}, cut {viewmod.CUT})" if score is not None else " (no pose, assumed)"
    if not sure:
        msg += " -- not certain; pass --view faceon or --view dtl if that's wrong"
    log(msg)
    if not opts.any_mode and v == "faceon":
        opts.faceon = True
    elif opts.any_mode and v == "faceon" and not opts.faceon:
        log("  note: this looks like a face-on clip; --head/--club/the tracer are for down-the-line clips")
    return v


def default_output(src: Path, opts: RenderOptions) -> Path:
    suffix = ("_faceon" if opts.faceon else "_analysis" if opts.head or opts.club else "_traced")
    return src.with_name(src.stem + suffix + ("_shorts" if opts.shorts else "") + ".mp4")


def _fit(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Scale into size keeping the aspect ratio, padded with the HUD's dark background."""
    W, H = size
    h, w = img.shape[:2]
    if (w, h) == (W, H):
        return img
    k = min(W / w, H / h)
    nw, nh = max(2, round(w * k)), max(2, round(h * k))
    out = np.full((H, W, 3), (18, 14, 12), np.uint8)
    x, y = (W - nw) // 2, (H - nh) // 2
    out[y:y + nh, x:x + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def render(src, opts: RenderOptions, *, log: Callable[[str], None] = print,
           progress: Callable[[str, float], None] | None = None,
           pick_points: Callable | None = None, pick_club: Callable | None = None,
           use_config: bool = True) -> Outputs:
    src = Path(src)
    if not src.exists():
        raise ValueError(f"{src} not found")
    if use_config:
        used = config.apply(opts, config.load())
        if used:
            log(f"from {config.path()}: {', '.join(used)}")
    opts.validate()
    info = video.probe(str(src))
    log(f"{src.name}: {info.width}x{info.height} @ {info.fps_float:.2f} fps, "
        f"{info.duration:.2f}s, {'HDR->SDR' if info.hdr else 'SDR'}, rotation {info.rotation}")
    the_view = resolve_view(src, info, opts, log)
    opts.normalise()
    landscape = info.width > info.height
    if opts.shorts and landscape and not opts.faceon:
        raise ValueError("--shorts on a landscape clip needs --faceon (its layout crops around you); "
                         "down-the-line clips need to be filmed in portrait for Shorts")
    out = Path(opts.output) if opts.output else default_output(src, opts)

    side = sidecar_path(src)
    if opts.faceon:
        geo = {}  # the DTL ball detector doesn't work face-on; faceon.analyse finds the ball itself
    elif opts.no_trace:
        geo = json.loads(side.read_text()) if side.exists() else auto_detect(info)
    elif side.exists() and not opts.repick and not opts.points:
        geo = json.loads(side.read_text())
        log(f"using saved points from {side.name} (--repick to change)")
    else:
        geo = analyse_and_pick(info, opts, log, pick_points)
        side.write_text(json.dumps(geo, indent=2))
        log(f"saved {side.name}")

    # Portrait Shorts: render at 1080 wide, then fit into 1080x1920.
    width = opts.width if opts.width is not None else (SHORTS[0] if opts.shorts and not landscape else None)
    W, H = video.scaled_size(info, width)
    P = lambda p: (p[0] * W, p[1] * H)  # noqa: E731
    fps = info.fps_float

    flight = None
    tail_len = 0.0
    if not opts.no_trace:
        flight = build_flight(P(geo["tee"]), [(f, *P((x, y))) for f, x, y in geo["tracked"]],
                              [P(p) for p in geo["points"]], geo["impact_frame"], fps, opts.flight_time,
                              apex_frac=opts.apex_at, smooth=opts.smooth)
        style = trace_render.Style.for_size(W, opts.color)
        last_needed = 0 if opts.keep_length else int(flight.end_frame + opts.hold * fps) + 1
        tail_len = opts.tail * flight.length
    else:
        last_needed = 0

    tracks: dict = {}
    hud = track = None
    if opts.head:
        try:
            import mediapipe  # noqa: F401
            from .hud import Hud
        except ImportError:
            raise RuntimeError("--head needs mediapipe and pillow: pip install -e '.[pose]'") from None
        track = tracks["head"] = head_track(info, src, opts, geo, log)
        hud = Hud(track, W, H, fps)

    chud = ct = None
    if opts.club:
        from .clubhud import ClubHud
        ct = tracks["club"] = club_track(info, src, opts, geo, log, pick_club)
        # With the head panel top-left, put this one at the bottom (over the mat), so the two
        # don't stack over the golfer or overlap side by side in a portrait frame.
        chud = ClubHud(ct, W, H, fps, corner="bottom" if hud is not None else "top")

    fhud = ft = None
    if opts.faceon:
        try:
            import mediapipe  # noqa: F401
            from .faceonhud import FaceOnHud
        except ImportError:
            raise RuntimeError("--faceon needs mediapipe and pillow: pip install -e '.[pose]'") from None
        ft = tracks["faceon"] = faceon_track(info, src, opts, log)
        fhud = FaceOnHud(ft, W, H, fps, shorts=opts.shorts and landscape)

    tip = report = None
    if opts.coach:
        tip, report = _coach(src, info, opts, geo, tracks, log)

    def tail_start(i: int, s: float) -> float | None:
        if not tail_len:
            return None
        if i <= flight.end_frame:
            return s - tail_len
        # Landed: the tail slides into the landing point over the hold.
        f = min(1.0, (i - flight.end_frame) / max(last_needed - 1 - flight.end_frame, 1))
        return flight.length - tail_len * (1 - f)

    out_size = fhud.out_size if fhud is not None else (W, H)
    if opts.shorts:
        out_size = SHORTS

    def paint(img, i, replay=False):
        if flight is not None:
            s = flight.progress(i)
            img = trace_render.draw(img, flight, s, style, head=i < flight.end_frame or bool(tail_len),
                                    tail_start=tail_start(i, s))
        if fhud is not None:
            img = fhud.draw(img, i, replay=replay)
        else:
            if chud is not None:
                img = chud.draw(img, i)
            if hud is not None:
                img = hud.draw(img, i, replay=replay)
            elif replay:
                img = chud.tag(img, "SLOW-MO REPLAY")
        return _fit(img, out_size) if opts.shorts else img

    # Frames kept (as JPEG, to bound memory) for the slow-mo replay: top -> just after impact.
    keep: dict[int, bytes] = {}
    r0 = r1 = -1
    ev = track if hud is not None else ct if chud is not None else ft
    if ev is not None and opts.replay_speed > 0:
        r0 = max(0, ev.top - round(0.2 * fps))
        r1 = ev.impact + round(0.35 * fps)
    snap_base = None
    # --faceon still: the source frames at address, top and (just before) impact.
    snap_want = ({int(np.floor(v)): k for k, v in ft.keyframes.items()} if ft is not None else {})
    snap_frames: dict[str, np.ndarray] = {}

    t = time.time()
    n_est = info.nb_frames or max(1, math.ceil(info.duration * fps))
    writer = video.Writer(str(out), info, out_size, crf=opts.crf, preset=opts.preset)
    i, last = 0, None
    try:
        for frame in video.read_frames(info, W):
            if r0 <= i <= r1:
                keep[i] = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
            if chud is not None and i == ct.address:
                snap_base = frame.copy()
            if i in snap_want:
                snap_frames[snap_want[i]] = frame.copy()
            writer.write(paint(frame, i))
            last, i = frame, i + 1
            if progress is not None and i % 10 == 0:
                progress("render", min(1.0, i / n_est))
        n_src = i
        while i < last_needed:  # freeze the finish while the ball is still in the air
            writer.write(paint(last, i))
            i += 1
        n_replay = 0
        if keep:
            repeat = max(1, round(1 / opts.replay_speed))
            for j, k in enumerate(sorted(keep)):
                f = cv2.imdecode(np.frombuffer(keep[k], np.uint8), cv2.IMREAD_COLOR)
                reps = repeat + (round(1.2 * fps) if k == ev.impact else 0)  # pause on impact
                img = paint(f, k, replay=True)
                for _ in range(reps):
                    writer.write(img)
                n_replay += reps
                if progress is not None:
                    progress("replay", (j + 1) / len(keep))
        n_card = 0
        if opts.tip_card and tip is not None:
            from . import tipcard
            card = tipcard.render(tip, out_size)
            n_card = round(4.0 * fps)
            for _ in range(n_card):
                writer.write(card)
    finally:
        writer.close()
    stills = []
    if snap_base is not None:
        snap = src.with_name(src.stem + "_plane.jpg")
        cv2.imwrite(str(snap), chud.snapshot(snap_base), [cv2.IMWRITE_JPEG_QUALITY, 92])
        stills.append(snap)
        log(f"wrote {snap}")
    if fhud is not None and len(snap_frames) == 3:
        snap = src.with_name(src.stem + "_faceon.jpg")
        cv2.imwrite(str(snap), fhud.snapshot(snap_frames), [cv2.IMWRITE_JPEG_QUALITY, 92])
        stills.append(snap)
        log(f"wrote {snap}")
    log(f"wrote {out} ({i + n_replay + n_card} frames: {n_src} from source + {i - n_src} freeze"
        f"{f' + {n_replay} replay' if n_replay else ''}{f' + {n_card} tip card' if n_card else ''})"
        f" in {time.time() - t:.1f}s")
    if tip is not None:
        log("")
        for line in tip.lines():
            log(line)
    if progress is not None:
        progress("done", 1.0)
    return Outputs(video=out, stills=stills, view=the_view, tracks=tracks, tip=tip, report=report or {})


def _coach(src: Path, info: video.VideoInfo, opts: RenderOptions, geo: dict, tracks: dict, log):
    """Run the coach on whatever was analysed. Down-the-line runs without --head also
    measure the head (pose is cached), so every clip gets a tip and the height rules,
    which rank above swing plane, are always checked."""
    from . import coach
    tr = dict(tracks)
    if "head" not in tr and not opts.faceon and geo.get("impact_frame") is not None:
        try:
            import mediapipe  # noqa: F401
            tr["head"] = head_track(info, src, opts, geo, lambda *_: None)
        except ImportError:
            if not tr:
                log("coach: skipped (needs the pose model: pip install -e '.[pose]')")
        except RuntimeError as e:
            if not tr:
                log(f"coach: skipped ({e})")
    if not tr:
        if geo.get("impact_frame") is None and not opts.faceon:
            log("coach: skipped (no impact frame found on this clip)")
        return None, None
    tip, report = coach.coach(src, tr)
    if tip is not None:
        log(f"saved {src.stem}.report.json and {coach.HISTORY}")
    return tip, report

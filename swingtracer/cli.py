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
you are, so its size can't set the scale at your body. --remember saves it to
the config file so later runs pick it up.

With no mode flag, the camera view is detected from the pose: a face-on clip
gets --faceon, a down-the-line clip the ball tracer. --view overrides that.

The work happens in pipeline.render(); this module is only the command line.
"""

from __future__ import annotations

import argparse
import sys

from . import config, pipeline, render
from .options import RenderOptions


def _fraction_pair(s: str) -> tuple[float, float]:
    try:
        x, y = (float(v) for v in s.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected X,Y like 0.55,0.24, got {s!r}") from None
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise argparse.ArgumentTypeError(f"{s!r}: X and Y are fractions of the frame, 0..1")
    return x, y


def _cv_pick_points(*a, **k):
    from .pick import pick  # OpenCV window, imported only when needed
    return pick(*a, **k)


def _cv_pick_club(*a, **k):
    from .pick_club import pick_club
    return pick_club(*a, **k)


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["serve"]:
        try:
            from .web.server import main as serve
        except ImportError:
            raise SystemExit("the app needs its extras: pip install -e '.[web]'") from None
        return serve(argv[1:])
    if argv[:1] == ["render"]:  # `swingtracer render CLIP ...` is the same as `swingtracer CLIP ...`
        argv = argv[1:]
    ap = argparse.ArgumentParser(prog="swingtracer",
                                 epilog="Run `swingtracer serve --clips FOLDER` for the app in your browser.",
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
                    help="1080x1920 (9:16) output for YouTube Shorts / Reels. Face-on landscape clips get "
                         "panels above and below a square crop of you; portrait clips are fitted as they are")
    ap.add_argument("--view", choices=["auto", "dtl", "faceon"], default="auto",
                    help="camera view when no mode is given (default: detect it from the pose)")
    ap.add_argument("--remember", action="store_true",
                    help="save --height-cm to the config file for later runs")
    ap.add_argument("--no-coach", dest="coach", action="store_false",
                    help="don't pick one thing to work on (and don't add the clip to history.jsonl)")
    ap.add_argument("--tip-card", action="store_true",
                    help="append the one-thing-to-work-on tip to the end of the video")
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
    opts = RenderOptions.from_namespace(args)
    try:
        opts.validate()
    except ValueError as e:
        ap.error(str(e))
    if args.remember:
        if args.height_cm is None:
            ap.error("--remember saves --height-cm; pass it too")
        print(f"saved height {args.height_cm:g} cm to {config.save({'height_cm': args.height_cm})}")
    try:
        pipeline.render(args.input, opts, pick_points=_cv_pick_points, pick_club=_cv_pick_club)
    except pipeline.Aborted:
        sys.exit("aborted")
    except (RuntimeError, ValueError) as e:
        sys.exit(f"error: {e}")

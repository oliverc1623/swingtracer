"""Interactive picker: click the ball's apex and landing (plus optional shape points).

Controls (shown in the window):
  left click   add a flight point (in order along the flight; last = landing)
  b + click    re-place the ball at address
  u            undo last point          r  clear points
  , / .        previous / next frame    t  toggle auto-tracked points
  i            mark current frame as impact (first frame with the ball gone)
  enter/space  accept                   q/esc  abort
"""

from __future__ import annotations

import cv2
import numpy as np

from .detect import find_flight
from .trajectory import build_flight

WIN = "tracer - click apex then landing, enter to accept"


def natural_apex(tracked: list[tuple[int, float, float]]) -> tuple[float, float] | None:
    """Where the ball would stall on screen if it kept decelerating as observed.

    From down-the-line the on-screen steps shrink roughly geometrically, so
    the remaining climb is about last_step * r / (1 - r).
    """
    if len(tracked) < 3:
        return None
    p = np.array([(x, y) for _, x, y in tracked], float)
    steps = np.hypot(*np.diff(p, axis=0).T)
    ratios = steps[1:] / np.maximum(steps[:-1], 1e-6)
    r = float(np.clip(ratios[-2:].mean(), 0.3, 0.85))
    d = p[-1] - p[-2]
    d /= max(np.hypot(*d), 1e-6)
    return tuple(p[-1] + d * steps[-1] * r / (1 - r))
HELP = ["click: add point (apex .. landing)", "b+click: move ball  u: undo  r: reset",
        ",/.: frame  i: set impact  t: auto points", "enter: accept  q: quit"]


def pick(frames: list[np.ndarray], tee: tuple[float, float] | None, radius: float,
         impact: int | None, tracked: list[tuple[int, float, float]], fps: float,
         flight_time: float, points: list[tuple[float, float]] | None = None,
         max_h: int = 900, smooth: float = 1.0) -> dict | None:
    """All coordinates are analysis-frame pixels. Returns the picked geometry or None."""
    h, w = frames[0].shape[:2]
    scale = min(1.0, max_h / h)
    radius = radius if radius > 0 else max(2.0, w * 0.004)
    start = impact if impact is not None else len(frames) // 2
    st = {
        "tee": tee, "points": list(points or []), "tracked": list(tracked), "use_tracked": True,
        "impact": impact, "ball_mode": tee is None,
        "frame": min(len(frames) - 1, start + max(len(tracked), 3)),
    }

    def retrack() -> None:
        # Tracked points belong to one ball + impact; redo them when either changes.
        if st["tee"] is not None and st["impact"] is not None:
            st["tracked"] = find_flight(frames, st["tee"], radius, st["impact"], fps)
        else:
            st["tracked"] = []

    def on_mouse(ev, x, y, flags, _):
        if ev != cv2.EVENT_LBUTTONDOWN:
            return
        p = (x / scale, y / scale)
        if st["ball_mode"]:
            st["tee"], st["ball_mode"] = p, False
            retrack()
        elif not st["points"] or np.hypot(x - st["points"][-1][0] * scale,
                                          y - st["points"][-1][1] * scale) > 6:
            st["points"].append(p)  # (a click within 6 px of the last one is a double-click)

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    try:
        while True:
            img = cv2.resize(frames[st["frame"]], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            S = lambda p: (int(p[0] * scale), int(p[1] * scale))  # noqa: E731
            trk = st["tracked"] if st["use_tracked"] else []
            if st["tee"] is not None and len(st["points"]) >= 2:
                try:
                    imp = st["impact"] if st["impact"] is not None else 0
                    fl = build_flight(st["tee"], trk, st["points"], imp, fps, flight_time,
                                      smooth=smooth)
                    cv2.polylines(img, [np.round(fl.pts * scale).astype(np.int32)], False,
                                  (40, 40, 255), 2, cv2.LINE_AA)
                except ValueError:
                    pass
            if st["tee"] is not None:
                cv2.circle(img, S(st["tee"]), 9, (0, 255, 0), 2, cv2.LINE_AA)
            for _, x, y in trk:
                cv2.circle(img, S((x, y)), 4, (255, 255, 0), -1, cv2.LINE_AA)
            nat = natural_apex(trk)
            if nat is not None:
                cx, cy = S(nat)
                cv2.drawMarker(img, (cx, cy), (255, 255, 0), cv2.MARKER_CROSS, 16, 1, cv2.LINE_AA)
                cv2.putText(img, "natural apex", (cx + 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (255, 255, 0), 1, cv2.LINE_AA)
            for i, p in enumerate(st["points"]):
                cv2.circle(img, S(p), 6, (0, 255, 255), -1, cv2.LINE_AA)
                label = "landing" if i == len(st["points"]) - 1 and i > 0 else str(i + 1)
                cv2.putText(img, label, (S(p)[0] + 8, S(p)[1] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 255), 1, cv2.LINE_AA)
            lines = [f"frame {st['frame']}  impact {st['impact']}  tracked {len(trk)}"] + HELP
            if st["ball_mode"]:
                lines.insert(0, ">> click the ball at address <<")
            for i, t in enumerate(lines):
                y = 22 + 20 * i
                cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WIN, img)

            k = cv2.waitKey(30) & 0xFF
            # Window closed with its close button. Only trust "not visible" once
            # we've seen it visible, in case a backend doesn't report the property.
            vis = cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE)
            if vis >= 1:
                st["seen"] = True
            elif st.get("seen"):
                return None
            if k in (13, 10, 32):
                if st["tee"] is not None and len(st["points"]) >= 2 and st["impact"] is not None:
                    return {"tee": st["tee"], "points": st["points"],
                            "tracked": trk, "impact": st["impact"]}
            elif k in (ord("q"), 27):
                return None
            elif k == ord("u") and st["points"]:
                st["points"].pop()
            elif k == ord("r"):
                st["points"].clear()
            elif k == ord("b"):
                st["ball_mode"] = True
            elif k == ord("i"):
                st["impact"] = st["frame"]
                retrack()
            elif k == ord("t"):
                st["use_tracked"] = not st["use_tracked"]
            elif k == ord(","):
                st["frame"] = max(0, st["frame"] - 1)
            elif k == ord("."):
                st["frame"] = min(len(frames) - 1, st["frame"] + 1)
    finally:
        cv2.destroyWindow(WIN)
        cv2.waitKey(1)

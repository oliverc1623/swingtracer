"""Correct the club tracker by hand (--fix-club).

Controls (shown in the window):
  , / .        previous / next frame      [ / ]  jump 5 frames
  left click   the clubhead is HERE on this frame (overrides the tracker)
  x            clear this frame's correction
  enter/space  accept (the club is re-tracked through your clicks)
  q/esc        abort
"""

from __future__ import annotations

import cv2
import numpy as np

from .club import ClubTrack

WIN = "club - click the clubhead on frames that are wrong, enter to accept"
HELP = [",/.: frame  [/]: 5 frames", "click: clubhead here  x: clear", "enter: accept  q: quit"]


def pick_club(frames: list[np.ndarray], ct: ClubTrack, overrides: dict[int, tuple[float, float]],
              max_h: int = 900) -> dict[int, tuple[float, float]] | None:
    """frames: analysis-size frames from 0 to at least the impact frame.
    Returns {frame: clubhead as a fraction of the frame} or None if aborted."""
    h, w = frames[0].shape[:2]
    scale = min(1.0, max_h / h)
    ov = dict(overrides)
    st = {"frame": ct.checkpoints.get("P6", ct.first)}

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            i = st["frame"]
            if ct.first < i <= ct.last:
                ov[i] = (x / scale / w, y / scale / h)

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    try:
        while True:
            i = st["frame"]
            img = cv2.resize(frames[i], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            S = lambda p: (int(p[0] * scale), int(p[1] * scale))  # noqa: E731
            if ct.has(i):
                k = ct.at(i)
                cv2.polylines(img, [np.round(ct.head[:k + 1] * scale).astype(np.int32)], False,
                              (0, 255, 255), 1, cv2.LINE_AA)
                col = (0, 140, 255) if ct.flag[k] == "estimated" else (0, 255, 0)
                cv2.line(img, S(ct.grip[k]), S(ct.head[k]), col, 2, cv2.LINE_AA)
                cv2.circle(img, S(ct.head[k]), 6, col, 2, cv2.LINE_AA)
            if i in ov:
                p = (ov[i][0] * w, ov[i][1] * h)
                cv2.drawMarker(img, S(p), (255, 0, 255), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
            flag = ct.flag[ct.at(i)] if ct.has(i) else "not tracked"
            name = next((n for n, f in ct.checkpoints.items() if f == i), "")
            lines = [f"frame {i}  {flag}  {name}".strip(), f"corrections: {len(ov)}"] + HELP
            for j, t in enumerate(lines):
                y = 22 + 20 * j
                cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WIN, img)

            k = cv2.waitKey(30) & 0xFF
            vis = cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE)
            if vis >= 1:
                st["seen"] = True
            elif st.get("seen"):
                return None
            if k in (13, 10, 32):
                return ov
            if k in (ord("q"), 27):
                return None
            if k == ord("x"):
                ov.pop(i, None)
            step = {ord(","): -1, ord("."): 1, ord("["): -5, ord("]"): 5}.get(k)
            if step:
                st["frame"] = int(np.clip(i + step, ct.first, min(ct.last, len(frames) - 1)))
    finally:
        cv2.destroyWindow(WIN)
        cv2.waitKey(1)

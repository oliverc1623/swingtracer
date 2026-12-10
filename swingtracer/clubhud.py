"""Swing-plane overlay for --club: plane lines, the clubhead trace, the live shaft,
and a panel with the checkpoint readouts. Also the still "plane snapshot".

Trace colours, from the top to impact: green = clubhead between the shaft-plane
and shoulder-plane lines, red = above the shoulder line ("over", steep), blue =
below the shaft line ("under", shallow). The backswing is drawn in white.
Frames where the shaft wasn't seen directly are dashed.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .club import ORDER, ClubTrack, downswing_summary, verdict
from .hud import DIM, GREEN, GREY, RED, SS, WHITE, _composite, _font

BLUE = (90, 170, 255)  # RGB
ZONE_RGB = {"in": GREEN, "over": RED, "under": BLUE}
VERDICT_RGB = {"on plane": GREEN, "steep": RED, "over": RED, "flat": BLUE, "under": BLUE}
SHAFT_LINE_RGB = (255, 255, 255)
SHOULDER_LINE_RGB = (255, 214, 110)
LABELS = {"P2": "P2", "P3": "P3", "top": "TOP", "P5": "P5", "P6": "P6", "impact": "IMPACT"}
SH = 4  # cv2 sub-pixel shift


def _bgr(rgb):
    return rgb[::-1]


def _P(p) -> tuple[int, int]:
    return int(round(p[0] * (1 << SH))), int(round(p[1] * (1 << SH)))


class ClubHud:
    def __init__(self, ct: ClubTrack, W: int, H: int, fps: float, corner: str = "top"):
        self.ct, self.W, self.H, self.fps = ct, W, H, fps
        self.s = s = W / ct.w  # analysis px -> output px
        # Size off the short side: W / 100 assumed portrait and doubled the panels on landscape clips.
        self.u = min(W, H) / 100
        self.head = ct.head * s
        self.grip = ct.grip * s
        self.strike = ct.strike * s if ct.strike is not None else None
        self.cp = {k: v for k, v in ct.checkpoints.items() if ct.has(v) or k == "impact"}
        self.metrics = {k: ct.metrics(v) for k, v in self.cp.items() if k not in ("top", "impact", "address")}
        self.summary = downswing_summary(ct)
        n = len(ct.u)
        self.zone_col = []
        z0 = self.summary["from"]  # colour from P5: around the top the clubhead is always "over"
        for k in range(n):
            i = ct.first + k
            if i < z0:
                self.zone_col.append(WHITE)
            else:
                self.zone_col.append(ZONE_RGB[ct.zone(ct.head[k])[0]])
        self.lines = []
        for (o, d), col, name in ((ct.shaft_plane, SHAFT_LINE_RGB, "SHAFT PLANE"),
                                  (ct.shoulder_plane, SHOULDER_LINE_RGB, "SHOULDER PLANE")):
            o, d = np.asarray(o) * s, np.asarray(d)
            self.lines.append((o - d * 0.06 * H, o + d * 3 * H, col, name, o, d))
        self.thick = max(2, round(0.45 * self.u))
        self.pw = round(54 * self.u)
        self._build_fonts()
        self.ph = self._panel_height()
        self.px = round(3 * self.u)
        self.py = round(H - 3 * self.u - self.ph) if corner == "bottom" else round(3 * self.u)

    # -- layers ----------------------------------------------------------------
    def _plane(self, img: np.ndarray, alpha: float = 1.0) -> None:
        """Plane zone wedge + dashed plane lines + labels."""
        (a0, a1, *_), (b0, b1, *_) = self.lines
        layer = img.copy()
        poly = np.array([a0, a1, b1, b0], np.float64)
        cv2.fillPoly(layer, [np.round(poly * (1 << SH)).astype(np.int32)], (130, 220, 160), cv2.LINE_AA, SH)
        cv2.addWeighted(layer, 0.10 * alpha, img, 1 - 0.10 * alpha, 0, img)
        dash = 1.8 * self.u
        for p0, p1, col, name, o, d in self.lines:
            L = float(np.hypot(*(p1 - p0)))
            for t in np.arange(0, L, dash * 2):
                q0, q1 = p0 + d * t, p0 + d * min(t + dash, L)
                cv2.line(img, _P(q0), _P(q1), (0, 0, 0), max(3, self.thick // 2) + 3, cv2.LINE_AA, SH)
                cv2.line(img, _P(q0), _P(q1), _bgr(col), max(2, self.thick // 2), cv2.LINE_AA, SH)

    def _trace(self, img: np.ndarray, i: int, ghost_after: bool = False) -> None:
        ct = self.ct
        if i < ct.first:
            return
        last = min(i, ct.last) - ct.first
        t = self.thick
        pts = self.head
        # Dark underlay first, so crossings stay readable.
        for k in range(1, last + 1):
            cv2.line(img, _P(pts[k - 1]), _P(pts[k]), (0, 0, 0), t + 4, cv2.LINE_AA, SH)
        for k in range(1, last + 1):
            col = _bgr(self.zone_col[k])
            if ct.flag[k] == "estimated" or ct.flag[k - 1] == "estimated":
                self._dashed(img, pts[k - 1], pts[k], col, t)
            else:
                cv2.line(img, _P(pts[k - 1]), _P(pts[k]), col, t, cv2.LINE_AA, SH)
        if self.strike is not None and i >= ct.impact_t and ct.last - ct.first == last:
            cv2.line(img, _P(pts[last]), _P(self.strike), (0, 0, 0), t + 4, cv2.LINE_AA, SH)
            self._dashed(img, pts[last], self.strike, _bgr(self.zone_col[last]), t)

    def _dashed(self, img, a, b, col, t) -> None:
        L = float(np.hypot(*(b - a)))
        if L < 1:
            return
        d = (b - a) / L
        dash = 1.2 * self.u
        for s in np.arange(0, L, dash * 1.8):
            cv2.line(img, _P(a + d * s), _P(a + d * min(s + dash, L)), col, t, cv2.LINE_AA, SH)

    def _shaft(self, img: np.ndarray, i: int) -> None:
        ct = self.ct
        if not (ct.first <= i <= ct.last):
            return
        k = ct.at(i)
        layer = img.copy()
        cv2.line(layer, _P(self.grip[k]), _P(self.head[k]), (255, 255, 255), max(2, self.thick // 2),
                 cv2.LINE_AA, SH)
        cv2.circle(layer, _P(self.head[k]), int(1.1 * self.u * (1 << SH)), _bgr(self.zone_col[k]), -1,
                   cv2.LINE_AA, SH)
        cv2.addWeighted(layer, 0.75, img, 0.25, 0, img)

    def _hands(self, img: np.ndarray, i: int) -> None:
        ct = self.ct
        last = min(i, ct.last) - ct.first
        if last < 1:
            return
        layer = img.copy()
        cv2.polylines(layer, [np.round(self.grip[:last + 1] * (1 << SH)).astype(np.int32)], False,
                      (235, 235, 235), max(1, self.thick // 3), cv2.LINE_AA, SH)
        cv2.addWeighted(layer, 0.45, img, 0.55, 0, img)

    # -- panel -----------------------------------------------------------------
    def _build_fonts(self) -> None:
        s = self.u * SS
        self.f_head = _font(2.2 * s, bold=True)
        self.f_row = _font(2.9 * s, bold=True)
        self.f_val = _font(2.4 * s)
        self.f_small = _font(2.0 * s)

    def _rows(self) -> list[str]:
        return [k for k in ORDER if k in self.metrics]

    def _panel_height(self) -> int:
        return round((5.0 + 1.4 + 5.4 * len(self._rows()) + 5.2 + 4.4 + 2.4) * self.u)

    def _panel(self, img: np.ndarray, i: int) -> None:
        ct, s = self.ct, self.u * SS
        W, H = self.pw * SS, self.ph * SS
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((0, 0, W - 1, H - 1), radius=int(2.2 * s), fill=(12, 14, 18, 200))
        pad = 2.8 * s
        y = 5.0 * s
        d.text((pad, y), "SWING PLANE", font=self.f_head, fill=GREY, anchor="ls")
        d.text((W - pad, y), "down the line, 2D", font=self.f_small, fill=DIM, anchor="rs")
        y += 1.4 * s
        x_v = pad + 8 * s  # verdict column
        for name in self._rows():
            m = self.metrics[name]
            y += 5.4 * s
            reached = i >= m["frame"]
            d.text((pad, y), LABELS[name], font=self.f_row, fill=WHITE if reached else DIM, anchor="ls")
            if not reached:
                d.text((x_v, y), "—", font=self.f_val, fill=DIM, anchor="ls")
                continue
            v = verdict(m)
            d.text((x_v, y), v.upper(), font=self.f_row, fill=VERDICT_RGB[v], anchor="ls")
            ang = None if m["foreshortened"] else f"shaft {m['angle_vs_plane']:+.0f}° vs plane"
            head = f"head {m['head_vs_hands']} hands"
            est = " (est.)" if m["flag"] == "estimated" else ""
            room = W - pad - (x_v + self.f_row.getlength(v.upper()) + 2 * s)
            for parts in ([ang, head], [ang], [head], []):
                txt = " · ".join(p for p in parts if p) + est
                if self.f_small.getlength(txt) <= room:
                    break
            d.text((W - pad, y), txt, font=self.f_small, fill=GREY, anchor="rs")
        y += 5.2 * s
        sm = self.summary
        c = sm["counts"]
        tot = max(1, sum(c.values()))
        if i >= ct.impact:
            d.text((pad, y), f"P5 to impact:  in zone {c['in']}/{tot} · over {c['over']} · under {c['under']}",
                   font=self.f_val, fill=WHITE, anchor="ls")
        else:
            d.text((pad, y), "P5 to impact:  —", font=self.f_val, fill=DIM, anchor="ls")
        y += 4.4 * s
        x = pad
        for label, col in (("in zone", GREEN), ("over (steep)", RED), ("under (shallow)", BLUE)):
            r = 0.8 * s
            d.ellipse((x, y - 1.6 * s - r, x + 2 * r, y - 1.6 * s + r), fill=col)
            x += 2 * r + 0.8 * s
            d.text((x, y), label, font=self.f_small, fill=DIM, anchor="ls")
            x += self.f_small.getlength(label) + 2.2 * s
        small = im.convert("RGBa").resize((self.pw, self.ph), Image.LANCZOS).convert("RGBA")
        _composite(img, small, self.px, self.py)

    # -- entry points ------------------------------------------------------------
    def tag(self, img: np.ndarray, text: str) -> np.ndarray:
        """A pill label in the top-right corner (the head HUD draws its own)."""
        out = img.copy()
        u = self.u
        f = _font(2.4 * u, bold=True)
        w, h = int(f.getlength(text) + 3 * u), int(4.6 * u)
        pill = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(pill)
        d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=(255, 255, 255, 230))
        d.text((w / 2, h / 2), text, font=f, fill=(20, 20, 20, 255), anchor="mm")
        _composite(out, pill, int(self.W - 3 * u - w), int(3 * u))
        return out

    def draw(self, frame: np.ndarray, i: int) -> np.ndarray:
        out = frame.copy()
        self._plane(out)
        self._hands(out, i)
        self._trace(out, i)
        if i <= self.ct.last:
            self._shaft(out, i)
        self._panel(out, i)
        return out

    def snapshot(self, base: np.ndarray) -> np.ndarray:
        """The whole swing on one frame: plane lines, full trace, ghosted shafts at each checkpoint."""
        ct = self.ct
        out = base.copy()
        self._plane(out)
        layer = out.copy()
        for name in ("P2", "P3", "top", "P5", "P6"):
            if name not in self.cp:
                continue
            k = ct.at(self.cp[name])
            m = self.metrics.get(name)
            col = VERDICT_RGB[verdict(m)] if m else WHITE
            g, h = self.grip[k], self.head[k]
            cv2.line(layer, _P(g), _P(h), (0, 0, 0), self.thick + 3, cv2.LINE_AA, SH)
            cv2.line(layer, _P(g), _P(h), _bgr(col), self.thick, cv2.LINE_AA, SH)
        cv2.addWeighted(layer, 0.6, out, 0.4, 0, out)
        self._hands(out, ct.last)
        self._trace(out, ct.last + 1)
        # Checkpoint labels at the clubhead.
        lab = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        d = ImageDraw.Draw(lab)
        f = _font(2.4 * self.u, bold=True)
        placed: list[tuple[float, float]] = []
        for name in ("P2", "P3", "top", "P5", "P6"):
            if name not in self.cp:
                continue
            x, y = self.head[ct.at(self.cp[name])]
            x = float(np.clip(x, 2 * self.u, self.W - 6 * self.u))
            y = float(np.clip(y, 3 * self.u, self.H - self.u))
            while any(abs(x - a) < 7 * self.u and abs(y - b) < 3 * self.u for a, b in placed):
                y += 3 * self.u  # don't stack labels on top of each other
            placed.append((x, y))
            d.text((x + 1.2 * self.u, y - 0.8 * self.u), LABELS[name], font=f, fill=WHITE, anchor="ls",
                   stroke_width=max(1, int(0.35 * self.u)), stroke_fill=(0, 0, 0))
        _composite(out, lab, 0, 0)
        self._panel(out, ct.impact + 1)
        return out

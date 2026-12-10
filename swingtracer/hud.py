"""Live head-movement overlay: a stats panel with a graph that draws itself as
the swing plays, plus an address reference line and a head marker on the golfer.

Numbers run live from address to impact, then lock to the impact value. Every
golfer stands up in the follow-through, so live numbers after impact would only
show large, meaningless values.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .head import HeadTrack

FONT_FILE = "/System/Library/Fonts/HelveticaNeue.ttc"
OK_CM, WARN_CM = 2.5, 5.0  # colour thresholds for |movement|
GREEN, AMBER, RED = (90, 220, 130), (255, 190, 70), (255, 95, 85)  # RGB
WHITE, GREY, DIM = (255, 255, 255), (186, 192, 200), (140, 147, 156)
SS = 2  # supersampling for the panel (PIL draws without anti-aliasing)
MINUS = "−"


def _font(size: float, bold: bool = False) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(FONT_FILE, max(8, int(size)), index=1 if bold else 0)
    except OSError:
        return ImageFont.load_default(size=max(8, int(size)))


def _fmt(v: float, unit: str) -> str:
    s = f"{abs(v):.1f}" if unit == "cm" else f"{abs(v):.0f}"
    return ("+" if v >= 0.05 else MINUS if v <= -0.05 else "") + s


class Hud:
    def __init__(self, track: HeadTrack, W: int, H: int, fps: float):
        self.t, self.W, self.H, self.fps = track, W, H, fps
        # Size off the short side: W / 100 assumed portrait and doubled the panels on landscape clips.
        self.u = u = min(W, H) / 100
        n = len(track.head)
        self.t0 = max(0, track.address - round(0.25 * fps))
        self.t1 = min(n - 1, track.impact + round(0.8 * fps))
        self.ups = np.array([track.up(i) for i in range(n)])
        self.fwds = np.array([track.fwd(i) for i in range(n)])
        self.up_imp, self.fwd_imp = track.up_at(track.impact_t), track.fwd_at(track.impact_t)
        cm = track.unit == "cm"
        self.ok, self.warn = (OK_CM, WARN_CM) if cm else (np.inf, np.inf)
        peak = np.abs(self.ups[self.t0:track.impact + 1]).max()
        self.yr = max(6.0 if cm else 30.0, peak * 1.25)  # graph's +/- range

        # Panel layout: baselines in units of u (1% of frame width) from the panel top.
        L = {"pad": 2.8}
        L["header"] = L["pad"] + 2.2
        L["label"] = L["header"] + 4.6
        L["number"] = L["label"] + 8.6
        L["graph_top"] = L["number"] + 3.2
        L["graph_bot"] = L["graph_top"] + 13
        L["ticks"] = L["graph_bot"] + 3.0
        L["stat_label"] = L["ticks"] + 4.4
        L["stat"] = L["stat_label"] + 4.4
        L["note"] = L["stat"] + 4.0
        self.layout = L
        self.px, self.py = round(3 * u), round(3 * u)
        self.pw, self.ph = round(48 * u), round((L["note"] + 2.0) * u)
        s = u * SS
        self.f_label = _font(2.2 * s, bold=True)
        self.f_phase = _font(2.2 * s)
        self.f_big = _font(8.6 * s, bold=True)
        self.f_mid = _font(4.0 * s, bold=True)
        self.f_unit = _font(2.8 * s)
        self.f_small = _font(2.0 * s)
        self.f_stat = _font(3.4 * s, bold=True)

    # -- helpers -------------------------------------------------------------
    def color(self, v: float, after_impact: bool = False) -> tuple[int, int, int]:
        if after_impact:
            return GREY
        a = abs(v)
        return GREEN if a <= self.ok else AMBER if a <= self.warn else RED

    def phase(self, i: int) -> str:
        t = self.t
        if abs(i - t.impact) <= 1:
            return "IMPACT"
        if i > t.impact:
            return "FOLLOW-THROUGH"
        if abs(i - t.top) <= 1:
            return "TOP"
        if i > t.top:
            return "DOWNSWING"
        if i > t.address:
            return "BACKSWING"
        return "ADDRESS"

    # -- drawing -------------------------------------------------------------
    def draw(self, frame: np.ndarray, i: int, replay: bool = False) -> np.ndarray:
        out = frame.copy()
        self._draw_marks(out, i)
        self._draw_panel(out, i)
        if replay:
            self._draw_tag(out, "SLOW-MO REPLAY")
        return out

    def _draw_marks(self, img: np.ndarray, i: int) -> None:
        """Dashed address line through the head, plus the head marker (locked at impact)."""
        t, u = self.t, self.u
        rx, ry = t.ref_point(self.W)
        if i >= t.impact:
            (hx, hy), up = t.point_at(t.impact_t, self.W), self.up_imp
        else:
            (hx, hy), up = t.point(i, self.W), self.ups[i]
        col = self.color(up)[::-1]  # BGR
        sh = 4
        P = lambda x, y: (int(round(x * (1 << sh))), int(round(y * (1 << sh))))  # noqa: E731
        thick = max(2, round(0.35 * u))
        # Dashed reference line, dark underlay for contrast on bright sky.
        x0, x1 = rx - 9 * u, rx + 9 * u
        dash = 1.6 * u
        for xa in np.arange(x0, x1, dash * 2):
            xb = min(xa + dash, x1)
            cv2.line(img, P(xa, ry), P(xb, ry), (0, 0, 0), thick + 3, cv2.LINE_AA, sh)
            cv2.line(img, P(xa, ry), P(xb, ry), (255, 255, 255), thick, cv2.LINE_AA, sh)
        # Connector from the line to the head, then the head dot.
        if abs(hy - ry) > 2:
            cv2.line(img, P(hx, ry), P(hx, hy), (0, 0, 0), thick + 3, cv2.LINE_AA, sh)
            cv2.line(img, P(hx, ry), P(hx, hy), col, thick, cv2.LINE_AA, sh)
        r = 1.1 * u
        if i < t.impact:
            cv2.circle(img, P(hx, hy), int(r * (1 << sh)) + (3 << sh) // 2, (0, 0, 0), -1, cv2.LINE_AA, sh)
            cv2.circle(img, P(hx, hy), int(r * (1 << sh)), col, -1, cv2.LINE_AA, sh)
        else:  # after impact: a ring marking where the head was at impact
            cv2.circle(img, P(hx, hy), int(r * (1 << sh)), (0, 0, 0), thick + 3, cv2.LINE_AA, sh)
            cv2.circle(img, P(hx, hy), int(r * (1 << sh)), col, thick, cv2.LINE_AA, sh)

    def _draw_tag(self, img: np.ndarray, text: str) -> None:
        u = self.u
        f = _font(2.4 * u, bold=True)
        tw = f.getlength(text)
        w, h = int(tw + 3 * u), int(4.6 * u)
        x, y = int(self.W - 3 * u - w), int(3 * u)
        tag = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(tag)
        d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=(255, 255, 255, 230))
        d.text((w / 2, h / 2), text, font=f, fill=(20, 20, 20, 255), anchor="mm")
        _composite(img, tag, x, y)

    def _draw_panel(self, img: np.ndarray, i: int) -> None:
        t, s, L = self.t, self.u * SS, self.layout
        W, H = self.pw * SS, self.ph * SS
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((0, 0, W - 1, H - 1), radius=int(2.2 * s), fill=(12, 14, 18, 200))
        pad = L["pad"] * s
        Ys = lambda key: L[key] * s  # noqa: E731
        locked = i >= t.impact
        up, fwd = (self.up_imp, self.fwd_imp) if locked else (self.ups[i], self.fwds[i])
        unit = t.unit

        # Header
        d.text((pad, Ys("header")), "HEAD vs ADDRESS", font=self.f_label, fill=GREY, anchor="ls")
        ph = self.phase(i)
        d.text((W - pad, Ys("header")), ph, font=self.f_phase, fill=WHITE if ph == "IMPACT" else GREY,
               anchor="rs")

        # Big number: up/down. Arrow triangle, number, unit.
        d.text((pad, Ys("label")), "UP / DOWN AT IMPACT" if locked else "UP / DOWN",
               font=self.f_small, fill=DIM, anchor="ls")
        c = self.color(up)
        y_num = Ys("number")
        ax, ah = pad + 1.8 * s, 2.1 * s
        ay = y_num - 3.4 * s
        if abs(up) >= 0.05:
            g = -1 if up > 0 else 1  # -1: arrow points up
            d.polygon([(ax - ah, ay - g * ah * 0.6), (ax + ah, ay - g * ah * 0.6), (ax, ay + g * ah * 0.9)], fill=c)
        nx = pad + 4.6 * s
        txt = _fmt(up, unit)
        d.text((nx, y_num), txt, font=self.f_big, fill=c, anchor="ls")
        d.text((nx + self.f_big.getlength(txt) + 0.8 * s, y_num), unit, font=self.f_unit, fill=GREY, anchor="ls")

        # Secondary: toward/away from the ball. Neutral colour: less reliable
        # than height (the far ear is hidden from a DTL camera, so its position
        # is partly guessed).
        d.text((W - pad, Ys("label")), "TOWARD BALL", font=self.f_small, fill=DIM, anchor="rs")
        d.text((W - pad, y_num), f"{_fmt(fwd, unit)} {unit}", font=self.f_mid, fill=WHITE, anchor="rs")

        # Graph
        gx0, gx1 = pad, W - pad
        gy0, gy1 = Ys("graph_top"), Ys("graph_bot")
        gmid = (gy0 + gy1) / 2
        X = lambda k: gx0 + (k - self.t0) / max(self.t1 - self.t0, 1) * (gx1 - gx0)  # noqa: E731
        Y = lambda v: gmid - np.clip(v / self.yr, -1, 1) * (gy1 - gy0) / 2  # noqa: E731
        d.rectangle((gx0, gy0, gx1, gy1), fill=(255, 255, 255, 14))
        if np.isfinite(self.ok):
            d.rectangle((gx0, Y(self.ok), gx1, Y(-self.ok)), fill=(90, 220, 130, 30))
        thin = max(1, int(0.2 * s))
        for xa in np.arange(gx0, gx1, 1.4 * s):
            d.line((xa, gmid, min(xa + 0.7 * s, gx1), gmid), fill=(255, 255, 255, 110), width=thin)
        d.text((gx0 + 0.8 * s, gy0 + 2.6 * s), f"+{self.yr:.0f} {unit}", font=self.f_small, fill=DIM, anchor="ls")
        d.text((gx0 + 0.8 * s, gy1 - 0.9 * s), f"{MINUS}{self.yr:.0f} {unit}", font=self.f_small, fill=DIM,
               anchor="ls")
        for k, name in ((t.top, "TOP"), (t.impact_t, "IMPACT")):
            if self.t0 <= k <= self.t1:
                fill = (255, 255, 255, 170 if i >= k else 60)
                d.line((X(k), gy0, X(k), gy1), fill=fill, width=thin)
                d.text((X(k), Ys("ticks")), name, font=self.f_small, fill=fill, anchor="ms")
        lw = max(2, int(0.55 * s))
        for k in range(self.t0, min(i, self.t1)):
            d.line((X(k), Y(self.ups[k]), X(k + 1), Y(self.ups[k + 1])),
                   fill=self.color(self.ups[k + 1], after_impact=k + 1 > t.impact), width=lw)
        if i >= self.t0:
            k = min(i, self.t1)
            r = 0.9 * s
            col = self.color(self.ups[k], after_impact=k > t.impact)
            d.ellipse((X(k) - r, Y(self.ups[k]) - r, X(k) + r, Y(self.ups[k]) + r), fill=col)
        for k, v in ((t.low, self.ups[t.low]), (t.impact_t, self.up_imp)):
            if i >= k:
                r = 1.0 * s
                d.ellipse((X(k) - r, Y(v) - r, X(k) + r, Y(v) + r), outline=WHITE, width=max(1, int(0.3 * s)))

        # Stats, revealed as the swing reaches them.
        def stat(x, anchor, label, val, reached):
            d.text((x, Ys("stat_label")), label, font=self.f_small, fill=DIM, anchor=anchor)
            txt = f"{_fmt(val, unit)} {unit}" if reached else "\u2014"
            d.text((x, Ys("stat")), txt, font=self.f_stat, fill=self.color(val) if reached else DIM, anchor=anchor)
        stat(pad, "ls", "LOWEST IN DOWNSWING", self.ups[t.low], i >= t.low)
        stat(W - pad, "rs", "AT IMPACT", self.up_imp, i >= t.impact)

        # Footnote: where the scale and impact frame came from.
        note = {"ball": "scale: golf ball", "height": "scale: golfer height",
                "": "no scale found: pixels"}[t.scale_src]
        if t.impact_estimated:
            note += " \u00b7 impact estimated from hands"
        elif t.impact_uncertainty >= 0.05:
            note += f" \u00b7 impact \u00b1{t.impact_uncertainty:.1f} {unit} ({self.fps:.0f} fps)"
        d.text((pad, Ys("note")), note, font=self.f_small, fill=DIM, anchor="ls")

        small = im.convert("RGBa").resize((self.pw, self.ph), Image.LANCZOS).convert("RGBA")
        _composite(img, small, self.px, self.py)


def _composite(img: np.ndarray, rgba: Image.Image, x: int, y: int) -> None:
    """Alpha-over an RGBA PIL image onto a BGR frame at (x, y), clipped to the frame."""
    a = np.asarray(rgba, dtype=np.float32)
    h, w = a.shape[:2]
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    a = a[y0 - y:y1 - y, x0 - x:x1 - x]
    alpha = a[..., 3:] / 255
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (roi * (1 - alpha) + a[..., 2::-1] * alpha).astype(np.uint8)

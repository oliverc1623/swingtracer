"""Face-on overlay for --faceon: address sway lines, the pelvis path, live spine /
shoulder / hip lines, a stats panel with a weight-shift graph, and a tempo bar.
Also the three-panel still (address | top | impact).

Numbers run live from address to impact, then lock to the impact value (every
golfer moves a lot in the follow-through, so live numbers there mean nothing).
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .faceon import (HEAD_AWAY_CM, HEAD_TOWARD_CM, PELVIS_IMPACT_CM, TEMPO_REF, TRAIL_SWAY_CM,
                     FaceOnTrack)
from .hud import AMBER, DIM, GREEN, GREY, MINUS, RED, SS, WHITE, _composite, _font

CYAN = (90, 200, 255)  # RGB: pelvis / hips
GOLD = (255, 214, 110)  # shoulders
SH = 4  # cv2 sub-pixel shift


def _bgr(rgb):
    return rgb[::-1]


def _P(p) -> tuple[int, int]:
    return int(round(p[0] * (1 << SH))), int(round(p[1] * (1 << SH)))


def _fmt(v: float, unit: str) -> str:
    s = f"{abs(v):.1f}" if unit in ("cm", "°") else f"{abs(v):.0f}"
    return ("+" if v >= 0.05 else MINUS if v <= -0.05 else "") + s


class FaceOnHud:
    def __init__(self, t: FaceOnTrack, W: int, H: int, fps: float, shorts: bool = False):
        self.t, self.W, self.H, self.fps = t, W, H, fps
        self.shorts = shorts
        if shorts and W <= H:
            raise ValueError("--shorts is for landscape clips; a portrait clip is already phone-shaped")
        self.k = W / t.px_w  # pose px -> output px
        # Size everything off the short side: W / 100 assumed a portrait clip and made the
        # panels twice as big (covering the golfer) on landscape ones.
        self.u = u = min(W, H) / 100
        self.cm = t.unit == "cm"
        n = t.n
        self.t0 = max(0, t.address - round(0.25 * fps))
        self.t1 = min(n - 1, t.impact + round(0.8 * fps))
        self.pel = np.array([t.dx("pelvis", i) for i in range(n)])
        self.hdx = np.array([t.dx("head", i) for i in range(n)])
        self.hdy = np.array([t.head_dy(i) for i in range(n)])
        self.trail = np.array([t.dx("trail_hip", i) for i in range(n)])
        self.spine = np.array([t.spine_tilt(i) for i in range(n)])
        ti = t.impact_t
        self.imp = {"pel": t.dx("pelvis", ti), "hdx": t.dx("head", ti), "hdy": t.head_dy(ti),
                    "spine": t.spine_tilt(ti)}
        peak = max(np.abs(self.pel[self.t0:t.impact + 1]).max(), np.abs(self.hdx[self.t0:t.impact + 1]).max())
        self.yr = max(6.0 if self.cm else 30.0, peak * 1.2)
        self.thick = max(2, round(0.35 * u))

        L = {"pad": 2.8}
        L["header"] = L["pad"] + 2.2
        L["label"] = L["header"] + 4.6
        L["number"] = L["label"] + 8.6
        L["graph_top"] = L["number"] + 3.4
        L["graph_bot"] = L["graph_top"] + 13
        L["ticks"] = L["graph_bot"] + 3.0
        L["stat_label"] = L["ticks"] + 4.4
        L["stat"] = L["stat_label"] + 4.4
        L["note"] = L["stat"] + 4.0
        self.layout = L
        self._place(L)
        s = self.pu * SS
        self.f_label = _font(2.2 * s, bold=True)
        self.f_phase = _font(2.2 * s)
        self.f_big = _font(8.6 * s, bold=True)
        self.f_unit = _font(2.8 * s)
        self.f_small = _font(2.0 * s)
        self.f_row = _font(3.0 * s, bold=True)
        self.f_stat = _font(3.4 * s, bold=True)
        self.f_tag = _font(2.2 * u, bold=True)

    def _place(self, L: dict) -> None:
        """Panel size and position. Portrait: stats panel top-left, tempo bar along the bottom.
        Landscape: both stacked in a column on the side of the golfer with more room, shrunk
        if needed so the column stays clear of the body."""
        t, u, W, H = self.t, self.u, self.W, self.H
        self.pu = pu = u  # panel unit
        self.panel_left = True
        self.landscape = W > H
        self.out_size = (W, H)
        if self.shorts:
            self._place_shorts(L)
            return
        if not self.landscape:
            self.px, self.py = round(3 * u), round(3 * u)
            self.pw, self.ph = round(56 * pu), round((L["note"] + 2.0) * pu)
            self.tw, self.th = round(94 * pu), round(13 * pu)
            self.tx, self.ty = round(3 * u), round(H - 3 * u - self.th)
            return
        names = ("head", "lead_hip", "trail_hip", "lead_sh", "trail_sh")
        xs = np.concatenate([[self.P(n, k)[0] for k in range(self.t0, self.t1 + 1)] for n in names])
        margin = 6 * u  # arms and elbows reach past the shoulder/hip joints
        lo, hi = np.percentile(xs, 2) - margin, np.percentile(xs, 98) + margin
        room_l, room_r = lo - 3 * u, W - 3 * u - hi
        self.panel_left = room_l >= room_r
        room = max(room_l, room_r)
        col_h = (L["note"] + 2.0) + 1.5 + 13  # panel + gap + tempo, in panel units
        pu = min(u, room / 56, (H - 6 * u) / col_h)
        self.pu = pu = max(pu, 0.6 * u)  # past this it's unreadable; overlap a little instead
        self.pw, self.ph = round(56 * pu), round((L["note"] + 2.0) * pu)
        self.tw, self.th = self.pw, round(13 * pu)
        self.px = round(3 * u) if self.panel_left else round(W - 3 * u - self.pw)
        self.py = round(3 * u)
        self.tx, self.ty = self.px, round(self.py + self.ph + 1.5 * pu)

    def _place_shorts(self, L: dict) -> None:
        """9:16 (1080x1920) layout for YouTube Shorts / Reels: stats panel on top, a square
        crop of the golfer in the middle, tempo bar below. Nothing sits over the golfer."""
        W, H = self.W, self.H
        CW, CH = 1080, 1920
        self.out_size = (CW, CH)
        side = H  # square crop, full height
        names = ("head", "pelvis", "lead_sh", "trail_sh")
        xs = np.concatenate([[self.P(n, k)[0] for k in range(self.t0, self.t1 + 1)] for n in names])
        cx = 0.5 * (np.percentile(xs, 2) + np.percentile(xs, 98))
        self.crop_x = int(np.clip(round(cx - side / 2), 0, W - side))
        self.crop_side = side
        m = 25
        vid_h = CW  # the square crop is scaled to the canvas width
        col = (L["note"] + 2.0) + 13  # panel + tempo heights, in panel units
        self.pu = pu = (CH - vid_h - 4 * m) / col
        self.pw, self.ph = CW - 2 * m, round((L["note"] + 2.0) * pu)
        self.px, self.py = m, m
        self.vid_y = self.py + self.ph + m
        self.tw, self.th = self.pw, round(13 * pu)
        self.tx, self.ty = m, self.vid_y + vid_h + m

    # -- colours ---------------------------------------------------------------
    def c_trail(self, v: float):
        if not self.cm:
            return WHITE
        sway = -v  # away from the target
        return GREEN if sway <= TRAIL_SWAY_CM[0] else AMBER if sway <= TRAIL_SWAY_CM[1] else RED

    def c_head(self, v: float):
        if not self.cm:
            return WHITE
        lim = HEAD_TOWARD_CM if v > 0 else HEAD_AWAY_CM
        return GREEN if abs(v) <= lim[0] else AMBER if abs(v) <= lim[1] else RED

    def c_pelvis_impact(self, v: float):
        if not self.cm:
            return WHITE
        return GREEN if v >= PELVIS_IMPACT_CM[0] else AMBER if v >= PELVIS_IMPACT_CM[1] else RED

    def phase(self, i: float) -> str:
        t = self.t
        if abs(i - t.impact_t) <= 1:
            return "IMPACT"
        if i > t.impact_t:
            return "FOLLOW-THROUGH"
        if abs(i - t.top) <= 1:
            return "TOP"
        if i > t.top:
            return "DOWNSWING"
        if i > t.address:
            return "BACKSWING"
        return "ADDRESS"

    # -- primitives ------------------------------------------------------------
    def _line(self, img, a, b, rgb, thick=None):
        th = thick or self.thick
        cv2.line(img, _P(a), _P(b), (0, 0, 0), th + 3, cv2.LINE_AA, SH)
        cv2.line(img, _P(a), _P(b), _bgr(rgb), th, cv2.LINE_AA, SH)

    def _dashed_v(self, img, x, y0, y1, rgb=WHITE):
        dash = 1.4 * self.u
        th = max(2, round(0.25 * self.u))
        for ya in np.arange(y0, y1, dash * 2):
            yb = min(ya + dash, y1)
            cv2.line(img, _P((x, ya)), _P((x, yb)), (0, 0, 0), th + 3, cv2.LINE_AA, SH)
            cv2.line(img, _P((x, ya)), _P((x, yb)), _bgr(rgb), th, cv2.LINE_AA, SH)

    def _dot(self, img, p, rgb, r, ring=False):
        R = int(r * (1 << SH))
        if ring:
            cv2.circle(img, _P(p), R, (0, 0, 0), self.thick + 3, cv2.LINE_AA, SH)
            cv2.circle(img, _P(p), R, _bgr(rgb), self.thick, cv2.LINE_AA, SH)
        else:
            cv2.circle(img, _P(p), R + (3 << SH) // 2, (0, 0, 0), -1, cv2.LINE_AA, SH)
            cv2.circle(img, _P(p), R, _bgr(rgb), -1, cv2.LINE_AA, SH)

    def _text(self, img, text, x, y, rgb=WHITE, size=2.2, anchor="lm"):
        f = _font(size * self.u * SS, bold=True)
        tw = int(f.getlength(text)) + int(2 * self.u * SS)
        th = int(size * self.u * SS * 1.8)
        im = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((self.u * SS, th / 2), text, font=f, fill=rgb, anchor="lm",
                                stroke_width=max(1, int(0.35 * self.u * SS)), stroke_fill=(0, 0, 0))
        im = im.convert("RGBa").resize((tw // SS, th // SS), Image.LANCZOS).convert("RGBA")
        m = self.u  # the text sits u px in from each side of its patch
        ox = {"l": m, "m": im.width / 2, "r": im.width - m}[anchor[0]]
        _composite(img, im, int(x - ox), int(y - im.height / 2))

    def P(self, name: str, i: float) -> np.ndarray:
        return self.t.point(name, i, self.W)

    def R(self, name: str) -> np.ndarray:
        return self.t.ref_point(name, self.W)

    # -- layers ----------------------------------------------------------------
    def _ref_lines(self, img):
        """Dashed vertical lines through the trail hip, lead hip and head at address."""
        t, u = self.t, self.u
        heel = t.heel_y * self.k
        for name in ("trail_hip", "lead_hip"):
            x, y = self.R(name)
            self._dashed_v(img, x, y - 7 * u, heel)
        x, y = self.R("head")
        self._dashed_v(img, x, y - 6 * u, y + 6 * u)

    def _body(self, img, i: float, labels: bool = True):
        t, u = self.t, self.u
        sp_a, sp_b = self.P("pelvis", i), self.P("mid_sh", i)
        self._line(img, self.P("lead_hip", i), self.P("trail_hip", i), CYAN)
        self._line(img, self.P("lead_sh", i), self.P("trail_sh", i), GOLD)
        self._line(img, sp_a, sp_b, WHITE)
        if labels:
            off = -t.target * 2.5 * u  # labels on the side away from the target
            self._text(img, f"spine {_fmt(t.spine_tilt(i), '°')}°", sp_b[0] + off * 3.2, (sp_a[1] + sp_b[1]) / 2,
                       WHITE, 2.0, "r" if t.target > 0 else "l")
            sh = self.P("trail_sh", i)
            self._text(img, f"{_fmt(t.shoulder_tilt(i), '°')}°", sh[0] + off, sh[1], GOLD, 2.0,
                       "r" if t.target > 0 else "l")
            hp = self.P("trail_hip", i)
            self._text(img, f"{_fmt(t.hip_tilt(i), '°')}°", hp[0] + off, hp[1], CYAN, 2.0,
                       "r" if t.target > 0 else "l")

    def _pelvis_path(self, img, i: float):
        t = self.t
        end = min(i, t.impact_t)
        if end <= t.address:
            return
        ks = np.arange(t.address, int(np.floor(end)) + 1)
        pts = [self.P("pelvis", k) for k in ks] + [self.P("pelvis", end)]
        th = max(2, round(0.28 * self.u))
        for a, b, k in zip(pts[:-1], pts[1:], ks):
            col = WHITE if k < t.top else CYAN
            cv2.line(img, _P(a), _P(b), (0, 0, 0), th + 3, cv2.LINE_AA, SH)
        for a, b, k in zip(pts[:-1], pts[1:], ks):
            col = WHITE if k < t.top else CYAN
            cv2.line(img, _P(a), _P(b), _bgr(col), th, cv2.LINE_AA, SH)

    def _markers(self, img, i: float):
        """Trail hip and head vs their address lines (locked at impact), pelvis dot, lead hip dot."""
        t, u = self.t, self.u
        locked = i >= t.impact_t
        ti = t.impact_t if locked else i
        for name, val, col_f in (("trail_hip", t.dx("trail_hip", ti), self.c_trail),
                                 ("head", t.dx("head", ti), self.c_head)):
            p, rx = self.P(name, ti), self.R(name)[0]
            col = col_f(val)
            if abs(p[0] - rx) > 2:
                self._line(img, (rx, p[1]), p, col)
            self._dot(img, p, col, 0.9 * u, ring=locked)
        self._dot(img, self.P("lead_hip", ti), WHITE, 0.6 * u, ring=locked)
        self._dot(img, self.P("pelvis", ti), CYAN, 0.8 * u, ring=locked)

    def _panel(self, img, i: float):
        t, s, L = self.t, self.pu * SS, self.layout
        W, H = self.pw * SS, self.ph * SS
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((0, 0, W - 1, H - 1), radius=int(2.2 * s), fill=(12, 14, 18, 200))
        pad = L["pad"] * s
        Y = lambda key: L[key] * s  # noqa: E731
        unit = t.unit
        locked = i >= t.impact_t
        ii = int(min(i, t.n - 1))
        pel = self.imp["pel"] if locked else self.pel[ii]
        hdx = self.imp["hdx"] if locked else self.hdx[ii]
        hdy = self.imp["hdy"] if locked else self.hdy[ii]
        spn = self.imp["spine"] if locked else self.spine[ii]

        d.text((pad, Y("header")), "FACE-ON", font=self.f_label, fill=GREY, anchor="ls")
        ph = self.phase(i)
        d.text((W - pad, Y("header")), ph, font=self.f_phase, fill=WHITE if ph == "IMPACT" else GREY, anchor="rs")

        # Big number: pelvis shift.
        d.text((pad, Y("label")), "PELVIS SHIFT AT IMPACT" if locked else "PELVIS SHIFT",
               font=self.f_small, fill=DIM, anchor="ls")
        c = self.c_pelvis_impact(pel) if locked else WHITE
        txt = _fmt(pel, unit)
        d.text((pad, Y("number")), txt, font=self.f_big, fill=c, anchor="ls")
        d.text((pad + self.f_big.getlength(txt) + 0.8 * s, Y("number")), unit, font=self.f_unit, fill=GREY,
               anchor="ls")

        # Right column: head side / height, spine tilt.
        cx = W * 0.53
        for k, (lab, val, u_, col) in enumerate((("HEAD SIDE", hdx, unit, self.c_head(hdx)),
                                                 ("HEAD UP", hdy, unit, WHITE),
                                                 ("SPINE TILT", spn, "°", WHITE))):
            y = Y("label") + k * 4.3 * s
            d.text((cx, y), lab, font=self.f_small, fill=DIM, anchor="ls")
            sfx = "°" if u_ == "°" else f" {u_}"
            d.text((W - pad, y), f"{_fmt(val, u_)}{sfx}", font=self.f_row, fill=col, anchor="rs")

        # Graph: pelvis and head sideways vs time.
        gx0, gx1 = pad, W - pad
        gy0, gy1 = Y("graph_top"), Y("graph_bot")
        gmid = (gy0 + gy1) / 2
        # Phase-scaled axis: the downswing is ~1/5 of the backswing's time, so give each phase its own span.
        knots_t = [self.t0, t.top, t.impact_t, self.t1]
        knots_x = [gx0, gx0 + 0.45 * (gx1 - gx0), gx0 + 0.75 * (gx1 - gx0), gx1]
        X = lambda k: float(np.interp(k, knots_t, knots_x))  # noqa: E731
        Yv = lambda v: gmid - np.clip(v / self.yr, -1, 1) * (gy1 - gy0) / 2  # noqa: E731
        # Solid colours throughout: PIL replaces alpha rather than blending, so a translucent fill
        # would punch a hole through the panel.
        d.rectangle((gx0, gy0, gx1, gy1), fill=(30, 33, 38, 215))
        thin = max(1, int(0.2 * s))
        for xa in np.arange(gx0, gx1, 1.4 * s):
            d.line((xa, gmid, min(xa + 0.7 * s, gx1), gmid), fill=(120, 124, 130, 215), width=thin)
        d.text((gx0 + 0.8 * s, gy0 + 2.6 * s), f"+{self.yr:.0f} {unit} toward target", font=self.f_small,
               fill=DIM, anchor="ls")
        d.text((gx0 + 0.8 * s, gy1 - 0.9 * s), f"{MINUS}{self.yr:.0f} {unit}", font=self.f_small, fill=DIM,
               anchor="ls")
        lx = gx0
        for lab, col in (("— pelvis", CYAN), ("— head", WHITE)):
            d.text((lx, Y("ticks")), lab, font=self.f_small, fill=col, anchor="ls")
            lx += self.f_small.getlength(lab) + 1.6 * s
        for k, name in ((t.top, "TOP"), (t.impact_t, "IMPACT")):
            if self.t0 <= k <= self.t1:
                fill = (200, 204, 210, 215) if i >= k else (80, 84, 90, 215)
                d.line((X(k), gy0, X(k), gy1), fill=fill, width=thin)
                d.text((X(k), Y("ticks")), name, font=self.f_small, fill=fill, anchor="ms")
        lw = max(2, int(0.5 * s))
        last = int(min(i, self.t1))
        for arr, col in ((self.hdx, WHITE), (self.pel, CYAN)):
            for k in range(self.t0, last):
                c = col if k + 1 <= t.impact_t else tuple(int(0.45 * v + 0.55 * 34) for v in col)
                d.line((X(k), Yv(arr[k]), X(k + 1), Yv(arr[k + 1])), fill=c, width=lw)
            if i >= self.t0:
                r = 0.8 * s
                d.ellipse((X(last) - r, Yv(arr[last]) - r, X(last) + r, Yv(arr[last]) + r), fill=col)

        # Stats, revealed as the swing reaches them.
        def stat(x, anchor, label, val, u_, col, reached):
            d.text((x, Y("stat_label")), label, font=self.f_small, fill=DIM, anchor=anchor)
            sfx = "°" if u_ == "°" else f" {u_}"
            txt = f"{_fmt(val, u_)}{sfx}" if reached else "—"
            d.text((x, Y("stat")), txt, font=self.f_stat, fill=col if reached else DIM, anchor=anchor)
        tr_top = t.dx("trail_hip", t.top)
        stat(pad, "ls", "TRAIL HIP @ TOP", tr_top, unit, self.c_trail(tr_top), i >= t.top)
        stat(W / 2, "ms", "HEAD @ IMPACT", self.imp["hdx"], unit, self.c_head(self.imp["hdx"]), locked)
        stat(W - pad, "rs", "SPINE @ IMPACT", self.imp["spine"], "°", WHITE, locked)

        note = {"height": "scale: golfer height", "ball": "scale: golf ball (reads low face-on)",
                "": "no scale: pixels (pass --height-cm)"}[t.scale_src]
        note += " · + = toward target"
        if t.impact_estimated:
            note += " · impact estimated"
        d.text((pad, Y("note")), note, font=self.f_small, fill=DIM, anchor="ls")

        small = im.convert("RGBa").resize((self.pw, self.ph), Image.LANCZOS).convert("RGBA")
        _composite(img, small, self.px, self.py)

    def _tempo(self, img, i: float):
        t = self.t
        s = self.pu * SS
        pw, ph = self.tw, self.th
        W, H = pw * SS, ph * SS
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((0, 0, W - 1, H - 1), radius=int(2.2 * s), fill=(12, 14, 18, 200))
        pad = 2.8 * s
        back, down = t.backswing_s, t.downswing_s
        T = back + down
        el = float(np.clip((i - t.address) / self.fps, 0, T))
        d.text((pad, 4.4 * s), "TEMPO", font=self.f_label, fill=GREY, anchor="ls")
        if el >= T - 1e-6:
            x = pad + self.f_label.getlength("TEMPO") + 2.0 * s
            txt = f"{t.tempo_ratio:.1f} : 1"
            d.text((x, 4.6 * s), txt, font=self.f_row, fill=WHITE, anchor="ls")
            cap_x = x + self.f_row.getlength(txt) + 1.5 * s
            cap = "backswing : downswing"
            # Skip the caption when the bar is too narrow and it would run into the 3:1 marker.
            ref_x = pad + T * TEMPO_REF / (TEMPO_REF + 1) / T * (W - 2 * pad)
            ref_left = ref_x - 1.2 * s - self.f_small.getlength(f"{TEMPO_REF:.0f}:1")
            if cap_x + self.f_small.getlength(cap) + 1.0 * s < ref_left:
                d.text((cap_x, 4.4 * s), cap, font=self.f_small, fill=DIM, anchor="ls")
        bx0, bx1 = pad, W - pad
        by0, by1 = 6.4 * s, 8.4 * s
        X = lambda sec: bx0 + sec / T * (bx1 - bx0)  # noqa: E731
        d.rounded_rectangle((bx0, by0, bx1, by1), radius=int(1.0 * s), fill=(60, 63, 68, 215))
        if el > 0:
            d.rectangle((bx0, by0, X(min(el, back)), by1), fill=(*WHITE, 230))
        if el > back:
            d.rectangle((X(back), by0, X(el), by1), fill=(*CYAN, 255))
        d.line((X(back), by0 - 0.6 * s, X(back), by1 + 0.6 * s), fill=(0, 0, 0, 255), width=max(1, int(0.3 * s)))
        # Where the top would fall at the reference ratio.
        rx = X(T * TEMPO_REF / (TEMPO_REF + 1))
        d.polygon([(rx - 0.8 * s, by0 - 1.5 * s), (rx + 0.8 * s, by0 - 1.5 * s), (rx, by0 - 0.3 * s)], fill=GREY)
        d.text((rx - 1.2 * s, by0 - 0.5 * s), f"{TEMPO_REF:.0f}:1", font=self.f_small, fill=DIM, anchor="rs")
        d.text((bx0, 11.4 * s), f"BACKSWING {min(el, back):.2f} s", font=self.f_small,
               fill=WHITE if el > 0 else DIM, anchor="ls")
        d.text((bx1, 11.4 * s), f"DOWNSWING {max(0.0, el - back):.2f} s", font=self.f_small,
               fill=CYAN if el > back else DIM, anchor="rs")
        small = im.convert("RGBa").resize((pw, ph), Image.LANCZOS).convert("RGBA")
        _composite(img, small, self.tx, self.ty)

    # -- public ------------------------------------------------------------------
    def draw(self, frame: np.ndarray, i: int, replay: bool = False) -> np.ndarray:
        out = frame.copy()
        self._ref_lines(out)
        self._pelvis_path(out, i)
        self._body(out, i)
        self._markers(out, i)
        if self.shorts:
            CW, CH = self.out_size
            canvas = np.full((CH, CW, 3), (18, 14, 12), np.uint8)
            sq = out[:, self.crop_x:self.crop_x + self.crop_side]
            canvas[self.vid_y:self.vid_y + CW] = cv2.resize(sq, (CW, CW), interpolation=cv2.INTER_AREA)
            out = canvas
        self._panel(out, i)
        self._tempo(out, i)
        if replay:
            self.tag(out, "SLOW-MO REPLAY", inplace=True)
        return out

    def tag(self, img: np.ndarray, text: str, inplace: bool = False) -> np.ndarray:
        out = img if inplace else img.copy()
        u, f = self.u, self.f_tag
        w, h = int(f.getlength(text) + 3 * u), int(4.6 * u)
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=(255, 255, 255, 230))
        d.text((w / 2, h / 2), text, font=f, fill=(20, 20, 20, 255), anchor="mm")
        if self.shorts:
            m = self.out_size[0] / 100
            _composite(out, im, int(self.out_size[0] - 3 * m - w), int(self.vid_y + 3 * m))
            return out
        x = self.W - 3 * u - w if self.panel_left else 3 * u
        _composite(out, im, int(x), int(3 * u))
        return out

    def snapshot(self, frames: dict[str, np.ndarray]) -> np.ndarray:
        """Address | top | impact side by side, cropped to the golfer, with key numbers under each."""
        t, u = self.t, self.u
        when = t.keyframes
        xs = np.concatenate([[self.P(n, k)[0] for n in ("head", "lead_hip", "trail_hip", "lead_sh", "trail_sh")]
                             for k in when.values()])
        x0 = int(max(0, xs.min() - 16 * u))
        x1 = int(min(self.W, xs.max() + 16 * u))
        y0 = int(max(0, min(self.P("head", k)[1] for k in when.values()) - 20 * u))
        y1 = int(min(self.H, t.heel_y * self.k + 8 * u))
        cw = x1 - x0
        cap_h = int(22.5 * u)
        sheet = np.zeros((y1 - y0 + cap_h, 3 * cw, 3), np.uint8)
        unit = t.unit
        for j, (name, k) in enumerate(when.items()):
            img = frames[name].copy()
            self._ref_lines(img)
            self._pelvis_path(img, k)
            self._body(img, k)
            self._markers(img, k + (0.001 if name == "impact" else 0))
            sheet[:y1 - y0, j * cw:(j + 1) * cw] = img[y0:y1, x0:x1]
            cap = Image.new("RGBA", (cw, cap_h), (12, 14, 18, 255))
            d = ImageDraw.Draw(cap)
            fb, fs = _font(3.2 * u, bold=True), _font(2.4 * u)
            d.text((2 * u, 4.2 * u), name.upper(), font=fb, fill=WHITE, anchor="ls")
            rows = [("pelvis", f"{_fmt(t.dx('pelvis', k), unit)} {unit}", CYAN),
                    ("trail hip", f"{_fmt(t.dx('trail_hip', k), unit)} {unit}", self.c_trail(t.dx('trail_hip', k))),
                    ("head side / height", f"{_fmt(t.dx('head', k), unit)} / {_fmt(t.head_dy(k), unit)} {unit}",
                     self.c_head(t.dx('head', k))),
                    ("spine tilt", f"{_fmt(t.spine_tilt(k), '°')}°", WHITE),
                    ("shoulders / hips", f"{_fmt(t.shoulder_tilt(k), '°')}° / {_fmt(t.hip_tilt(k), '°')}°",
                     WHITE)]
            for r, (lab, val, col) in enumerate(rows):
                y = 8.2 * u + r * 3.2 * u
                d.text((2 * u, y), lab, font=fs, fill=DIM, anchor="ls")
                d.text((cw - 2 * u, y), val, font=fs, fill=col, anchor="rs")
            _composite(sheet, cap, j * cw, y1 - y0)
        foot_h = int(6 * u)
        foot = Image.new("RGBA", (3 * cw, foot_h), (12, 14, 18, 255))
        d = ImageDraw.Draw(foot)
        d.text((2 * u, foot_h / 2),
               f"tempo {t.backswing_s:.2f} s back / {t.downswing_s:.2f} s down = {t.tempo_ratio:.1f} : 1"
               f"   ·   + = toward target   ·   "
               + {"height": "scale: golfer height", "ball": "scale: ball (reads low)",
                  "": "pixels (no --height-cm)"}[t.scale_src],
               font=_font(2.4 * u), fill=GREY, anchor="lm")
        out = np.zeros((sheet.shape[0] + foot_h, sheet.shape[1], 3), np.uint8)
        out[:sheet.shape[0]] = sheet
        _composite(out, foot, 0, sheet.shape[0])
        return out

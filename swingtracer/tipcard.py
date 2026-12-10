"""End card with the coach's tip (--tip-card): a still frame appended to the video."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .hud import AMBER, DIM, GREY, WHITE, _font


def _wrap(d: ImageDraw.ImageDraw, text: str, font, width: float) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if d.textlength(trial, font=font) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def render(tip, size: tuple[int, int]) -> np.ndarray:
    """BGR frame of `size` with the tip laid out top to bottom, wrapped to fit."""
    W, H = size
    u = min(W, H) / 100
    im = Image.new("RGB", (W, H), (12, 14, 18))
    d = ImageDraw.Draw(im)
    pad = 6 * u
    width = W - 2 * pad
    f_kicker, f_title = _font(3.4 * u, bold=True), _font(6.8 * u, bold=True)
    f_label, f_body = _font(3.1 * u, bold=True), _font(3.9 * u)

    blocks = [("kicker", f"ONE THING TO WORK ON  ·  {tip.tier.upper()}", f_kicker, AMBER),
              ("title", tip.title, f_title, WHITE)]
    for label, text in (("WHY", tip.why), ("FEEL", tip.feel), ("DRILL", tip.drill),
                        ("DONE WHEN", tip.fixed_when if tip.fixed_when != "-" else "")):
        if text:
            blocks.append(("label", label, f_label, DIM))
            blocks.append(("body", text, f_body, GREY))

    def height(scale: float) -> float:
        total = 0.0
        for kind, text, font, _ in blocks:
            f = font.font_variant(size=max(8, int(font.size * scale)))
            n = len(_wrap(d, text, f, width))
            total += n * f.size * 1.3 + (2.5 * u if kind in ("title", "body") else 0.6 * u)
        return total

    scale = 1.0
    while scale > 0.5 and height(scale) > H - 2 * pad:  # shrink to fit short frames
        scale -= 0.05
    y = max(pad, (H - height(scale)) / 2)
    for kind, text, font, col in blocks:
        f = font.font_variant(size=max(8, int(font.size * scale)))
        for line in _wrap(d, text, f, width):
            d.text((pad, y), line, font=f, fill=col)
            y += f.size * 1.3
        y += 2.5 * u if kind in ("title", "body") else 0.6 * u
    return np.asarray(im)[..., ::-1].copy()

"""Unit checks for the pieces Phase 1 split out of the CLI: options, config, view, ball mask, Shorts fit."""

from __future__ import annotations

import argparse

import cv2
import numpy as np
import pytest

from swingtracer import config, faceon, pipeline, view
from swingtracer.options import RenderOptions


# ------------------------------------------------------------------ options

def test_faceon_implies_no_trace():
    o = RenderOptions(faceon=True).normalise()
    assert o.no_trace


def test_fix_club_implies_club():
    assert RenderOptions(fix_club=True).normalise().club


@pytest.mark.parametrize("kw, msg", [
    ({"faceon": True, "head": True}, "can't be combined"),
    ({"no_trace": True}, "nothing to draw"),
    ({"top_frame": 10}, "--top-frame only works with --faceon"),
    ({"height_cm": 50}, "--height-cm"),
    ({"points": [(0.5, 0.5)]}, "at least two points"),
    ({"view": "sideways"}, "--view"),
    ({"replay_speed": 1.0}, "--replay-speed"),
])
def test_invalid_options(kw, msg):
    with pytest.raises(ValueError, match=msg):
        RenderOptions(**kw).normalise()


def test_from_namespace_ignores_cli_only_args():
    ns = argparse.Namespace(input="x.mp4", remember=True, faceon=True, height_cm=180.0)
    o = RenderOptions.from_namespace(ns)
    assert o.faceon and o.height_cm == 180.0


# ------------------------------------------------------------------ config

def test_config_roundtrip(tmp_path):
    p = tmp_path / "swingtracer" / "config.toml"
    assert config.load(p) == {}
    config.save({"height_cm": 183}, p)
    assert config.load(p) == {"height_cm": 183.0}


def test_config_fills_only_missing(tmp_path):
    o = RenderOptions()
    assert config.apply(o, {"height_cm": 183.0}) == ["height 183 cm"]
    assert o.height_cm == 183.0
    o = RenderOptions(height_cm=170.0)
    assert config.apply(o, {"height_cm": 183.0}) == [] and o.height_cm == 170.0


def test_config_rejects_unknown_and_bad(tmp_path):
    p = tmp_path / "c.toml"
    with pytest.raises(ValueError, match="unknown"):
        config.save({"shoe_size": 10}, p)
    p.write_text("height_cm = [")
    with pytest.raises(ValueError, match="valid TOML"):
        config.load(p)


# ------------------------------------------------------------------ view

def _pose(shoulder_dx: float, ankle_dx: float, n: int = 40) -> dict:
    """Normalised landmarks for a 720x1280 frame: torso 200 px tall."""
    w, h = 720, 1280
    lm = [[0.5, 0.5, 1.0] for _ in range(33)]
    cx = 360

    def put(k, x, y):
        lm[k] = [x / w, y / h, 1.0]
    put(view.L_SH, cx + shoulder_dx / 2, 400), put(view.R_SH, cx - shoulder_dx / 2, 400)
    put(view.L_HIP, cx + 30, 600), put(view.R_HIP, cx - 30, 600)
    put(view.L_ANK, cx + ankle_dx / 2, 1000), put(view.R_ANK, cx - ankle_dx / 2, 1000)
    return {"width": w, "height": h, "lm": [lm] * n}


def test_view_faceon():
    v, s, sure = view.classify(_pose(160, 200))  # (160 + 200) / 200 = 1.8
    assert v == "faceon" and sure and s == pytest.approx(1.8)


def test_view_dtl():
    v, s, sure = view.classify(_pose(20, 30))
    assert v == "dtl" and sure


def test_view_unsure_band():
    v, s, sure = view.classify(_pose(120, 140))  # 1.3: just under the cut, inside the unsure band
    assert v == "dtl" and not sure


def test_view_no_pose():
    assert view.classify({"width": 720, "height": 1280, "lm": [None] * 5}) == ("dtl", None, False)


# ------------------------------------------------------------------ ball mask

def _blobs(mask):
    n, _, st, _ = cv2.connectedComponentsWithStats(mask)
    return [st[k] for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 20]


@pytest.mark.parametrize("bgr", [(235, 235, 235), (120, 205, 215)])  # white; pale range-ball yellow
def test_ball_mask_finds_ball_split_by_seam(bgr):
    img = np.full((80, 80, 3), (60, 120, 40), np.uint8)  # green mat (BGR)
    cv2.circle(img, (40, 40), 6, bgr, -1)
    cv2.line(img, (34, 40), (46, 40), (40, 60, 70), 1)  # dark seam across the middle
    blobs = _blobs(faceon.ball_mask(img))
    assert len(blobs) == 1, "the seam must not split the ball in two"
    assert 9 <= blobs[0][cv2.CC_STAT_WIDTH] <= 15


def test_ball_mask_ignores_mat():
    img = np.full((80, 80, 3), (60, 120, 40), np.uint8)
    assert _blobs(faceon.ball_mask(img)) == []


# ------------------------------------------------------------------ shorts fit

def test_fit_portrait_into_shorts():
    img = np.full((1440, 1080, 3), 200, np.uint8)  # 3:4
    out = pipeline._fit(img, pipeline.SHORTS)
    assert out.shape == (1920, 1080, 3)
    assert (out[0, 540] == (18, 14, 12)).all() and (out[960, 540] == 200).all()


def test_fit_exact_size_is_untouched():
    img = np.zeros((1920, 1080, 3), np.uint8)
    assert pipeline._fit(img, pipeline.SHORTS) is img

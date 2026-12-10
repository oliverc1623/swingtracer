"""The coach: which rule fires, which one becomes the focus, and how a focus carries across clips.

Metrics are hand-built from real clips' numbers (face-on Dec 9 / Apr 13, down the line
Nov 21 / Nov 26), so no video is needed.
"""

from __future__ import annotations

import json

import pytest

from swingtracer import coach, faceon, tipcard

DEC9 = dict(view="faceon", unit="cm", head_top=-11.1, head_impact=13.3, pelvis_top=-2.8, pelvis_impact=2.7,
            spine_impact=-5.9, head_dy_impact=-4.4, backswing_s=0.9, downswing_s=0.36, tempo_ratio=2.5,
            top_src="club")
APR13 = dict(DEC9, head_top=-15.7, head_impact=3.2, pelvis_top=-2.4, pelvis_impact=2.5, spine_impact=-3.7,
             backswing_s=1.6, downswing_s=0.31, tempo_ratio=5.2)
GOOD_FACEON = dict(DEC9, head_top=-3.0, head_impact=1.0, pelvis_impact=8.0, spine_impact=4.0,
                   backswing_s=0.85, downswing_s=0.3, tempo_ratio=2.8)
NOV21 = dict(view="dtl", unit="cm", head_drop=-5.3, head_up_impact=2.0, head_rise=7.3,
             plane_under=3, plane_over=0, plane_in=1, plane_frames=4)
NOV26 = dict(view="dtl", unit="cm", head_drop=-13.5, head_up_impact=-10.0, head_rise=3.5)


def ids(m):
    return [r.id for r, _ in coach.evaluate(m)]


def test_dec9_lunge_is_the_focus():
    assert ids(DEC9)[0] == "head_lunge"


def test_apr13_sway_is_the_focus():
    assert ids(APR13)[0] == "head_sway"


def test_pivot_beats_tempo():
    fired = ids(APR13)
    assert "tempo_ratio" in fired and fired.index("tempo_ratio") > fired.index("head_sway")


def test_dtl_rules():
    assert ids(NOV21)[0] == "stand_up" and "plane_under" in ids(NOV21)
    assert ids(NOV26) == ["head_dip"]


def test_clean_swing_fires_nothing():
    assert ids(GOOD_FACEON) == []


def test_cm_rules_need_a_scale():
    fired = coach.evaluate(dict(APR13, unit="px"))
    assert fired and all(not r.cm for r, _ in fired)  # only tempo rules, which don't need cm


def test_tempo_needs_the_club_top():
    assert "tempo_ratio" not in ids(dict(APR13, top_src="hands"))


def test_hud_and_coach_share_thresholds():
    assert faceon.HEAD_TOWARD_CM == coach.THRESH["head_toward_cm"]
    assert faceon.PELVIS_IMPACT_CM == coach.THRESH["pelvis_impact_cm"]


def test_why_text_uses_magnitudes():
    tip, _ = coach.advise(_clip("a"), APR13, [], record=False, date="2025-04-13")
    assert "16 cm away" in tip.why and "-16" not in tip.why


# --------------------------------------------------------------------------- history

def _clip(name, folder=None):
    from pathlib import Path
    return (folder or Path("/nonexistent")) / f"{name}.mp4"


def _run(tmp_path, name, m, date):
    tip, rep = coach.advise(_clip(name, tmp_path), m, [], date=date)
    return tip


def test_first_clip_is_new_and_recorded(tmp_path):
    tip = _run(tmp_path, "a", APR13, "2025-04-13")
    assert tip.rule == "head_sway" and tip.status == "new"
    hist = coach.load_history(tmp_path)
    assert [e["focus"] for e in hist] == ["head_sway"]
    assert json.loads((tmp_path / "a.report.json").read_text())["tip"]["rule"] == "head_sway"


def test_focus_sticks_while_comparable(tmp_path):
    _run(tmp_path, "a", APR13, "2025-04-13")
    # head_sway still fires and nothing much bigger in the same tier: keep it
    m = dict(APR13, head_top=-14.0, head_impact=6.0)  # small lunge appears
    tip = _run(tmp_path, "b", m, "2025-04-20")
    assert tip.rule == "head_sway" and tip.status == "ongoing"
    assert [round(v, 1) for _, v in tip.trend] == [-15.7, -14.0]


def test_much_bigger_problem_takes_over(tmp_path):
    _run(tmp_path, "a", APR13, "2025-04-13")
    tip = _run(tmp_path, "b", DEC9, "2026-12-09")
    assert tip.rule == "head_lunge" and tip.status.startswith("new: bigger")


def test_on_target_streak_then_done(tmp_path):
    _run(tmp_path, "a", APR13, "2025-04-13")
    fixed = dict(APR13, head_top=-3.0)  # sway fixed; weight shift etc. still fire
    t1 = _run(tmp_path, "b", fixed, "2025-04-20")
    assert t1.rule != "head_sway" and "on target 1/3" in t1.status  # this clip is the first on target
    t2 = _run(tmp_path, "c", fixed, "2025-04-27")
    # the new focus from clip b is now the previous one; it still fires, so it continues
    assert t2.rule == t1.rule and t2.status == "ongoing"


def test_rerunning_a_clip_replaces_its_entry(tmp_path):
    _run(tmp_path, "a", APR13, "2025-04-13")
    _run(tmp_path, "a", APR13, "2025-04-13")
    assert len(coach.load_history(tmp_path)) == 1


def test_older_clip_ignores_newer_history(tmp_path):
    _run(tmp_path, "b", DEC9, "2026-12-09")
    tip = _run(tmp_path, "a", APR13, "2025-04-13")  # analysed later, filmed earlier
    assert tip.status == "new" and len(tip.trend) == 1


def test_views_keep_separate_focus(tmp_path):
    _run(tmp_path, "a", APR13, "2025-04-13")
    tip = _run(tmp_path, "b", NOV21, "2026-11-21")
    assert tip.rule == "stand_up" and tip.status == "new"


def test_corrupt_history_line_is_skipped(tmp_path):
    (tmp_path / coach.HISTORY).write_text("{not json\n")
    assert _run(tmp_path, "a", APR13, "2025-04-13").rule == "head_sway"


def test_low_confidence_flag(tmp_path):
    tip, _ = coach.advise(_clip("a", tmp_path), APR13, ["impact was estimated from the hands"],
                          record=False, date="2025-04-13")
    assert tip.confidence == "low"


@pytest.mark.parametrize("size", [(1080, 1920), (1920, 1080)])
def test_tip_card_fits(size):
    tip, _ = coach.advise(_clip("a"), DEC9, [], record=False, date="2026-12-09")
    img = tipcard.render(tip, size)
    assert img.shape == (size[1], size[0], 3)

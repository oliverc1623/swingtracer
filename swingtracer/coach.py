"""One thing to work on, picked from a clip's numbers and the clips before it.

Rules are grouped in tiers, worked on in this order:
  1 pivot      (face-on)       head and hips moving the right way
  2 height     (down the line) head dipping, or standing up through impact
  3 plane      (--club)        clubhead under or over the plane in the downswing
  4 tempo      (face-on)       backswing length and backswing:downswing ratio
The focus is the highest tier with a rule firing, then the most severe rule in it.
A focus carries over to the next clip of the same view while it still fires and is
still comparable to the biggest problem (same tier, at least STICK_RATIO of its
severity), so the advice doesn't flip between similar faults from swing to swing.
When it stops firing, the tip says so and counts clips on target ("2/3"); after 3 in
a row it's done.

Thresholds are provisional, picked from the clips seen so far and common coaching
ranges, not from a published standard. They live in one place (THRESH): the face-on
HUD's green/amber/red bands read the same tuples, and a rule fires where the HUD turns red.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

# --------------------------------------------------------------------------- thresholds

THRESH = {
    # (green up to, red beyond) bands, cm, + = toward the target
    "head_toward_cm": (2.5, 5.0),  # head toward the target at impact
    "head_away_cm": (5.0, 10.0),  # head away from the target at the top (some is normal)
    "trail_sway_cm": (2.5, 5.0),  # trail hip sliding away from the target beyond its address line
    "pelvis_impact_cm": (5.0, 0.0),  # pelvis toward the target at impact: >= first green, < second red
    "tempo_ref": 3.0,  # commonly quoted backswing:downswing ratio
    "spine_impact_deg": -3.0,  # spine tilt at impact (+ = away from target); below this = reverse tilt
    "head_drop_cm": 6.0,  # head lower than address in the downswing
    "head_rise_cm": 5.0,  # head rising from its low point to impact
    "plane_frames": 2,  # downswing frames out of the zone before it counts
    "backswing_s": 1.2,  # longest backswing before it's "slow"
    "tempo_ratio": (2.2, 3.8),  # backswing:downswing outside this
}
STICK_CLIPS = 3  # clips in a row on target before a focus is done
STICK_RATIO = 0.5  # keep the old focus while its severity is at least this share of the top rule's
HISTORY = "history.jsonl"


# --------------------------------------------------------------------------- metrics

def metrics_from(tracks: dict) -> tuple[dict, list[str]]:
    """Flat dict of the numbers the rules read, plus notes on how much to trust them."""
    m: dict = {}
    notes: list[str] = []
    ft = tracks.get("faceon")
    if ft is not None:
        ti = ft.impact_t
        m.update(view="faceon", unit=ft.unit,
                 head_top=ft.dx("head", ft.top), head_impact=ft.dx("head", ti),
                 pelvis_top=ft.dx("pelvis", ft.top), pelvis_impact=ft.dx("pelvis", ti),
                 spine_impact=ft.spine_tilt(ti), head_dy_impact=ft.head_dy(ti),
                 backswing_s=ft.backswing_s, downswing_s=ft.downswing_s, tempo_ratio=ft.tempo_ratio,
                 top_src=getattr(ft, "top_src", "hands"))
        if ft.impact_estimated:
            notes.append("impact was estimated from the hands (no ball seen leaving)")
        if ft.unit != "cm":
            notes.append("no height set, so distances are in pixels: pass --height-cm 180 --remember")
        if m["top_src"] == "hands":
            notes.append("top of backswing from the hands (club not found), so tempo isn't judged")
    ht = tracks.get("head")
    if ht is not None:
        m.setdefault("view", "dtl")
        m.update(unit=ht.unit, head_drop=ht.up(ht.low), head_up_impact=ht.up_at(ht.impact_t),
                 head_rise=ht.up_at(ht.impact_t) - ht.up(ht.low))
        if ht.impact_estimated:
            notes.append("impact was estimated from the hands (no ball seen leaving)")
        if ht.unit != "cm":
            notes.append("no scale for the head (no ball found): pass --height-cm")
    ct = tracks.get("club")
    if ct is not None:
        from .club import downswing_summary
        s = downswing_summary(ct)
        m.setdefault("view", "dtl")
        m.update(plane_under=s["counts"]["under"], plane_over=s["counts"]["over"],
                 plane_in=s["counts"]["in"], plane_frames=sum(s["counts"].values()))
    clean = {k: (round(float(v), 2) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
             for k, v in m.items()}
    return clean, list(dict.fromkeys(notes))


# --------------------------------------------------------------------------- rules

@dataclass
class Rule:
    id: str
    tier: int
    view: str
    needs: tuple[str, ...]  # metric keys that must be present
    severity: Callable[[dict], float | None]  # > 0 when it fires
    title: str
    why: str  # format string over the metrics
    feel: str
    drill: str
    fixed_when: str
    key: str  # metric to show the trend of
    cm: bool = True  # distances in cm required


def _over(v: float, lim: float, scale: float) -> float | None:
    return (v - lim) / scale if v > lim else None


T = THRESH
RULES: list[Rule] = [
    Rule("head_lunge", 1, "faceon", ("head_impact", "pelvis_impact"),
         lambda m: (None if m["head_impact"] <= T["head_toward_cm"][1] else
                    (m["head_impact"] - T["head_toward_cm"][1]) / 5
                    + max(0.0, T["pelvis_impact_cm"][0] - m["pelvis_impact"]) / 5),
         "Keep your head back and let your hips lead",
         "At impact your head is {head_impact:+.0f} cm toward the target but your pelvis only "
         "{pelvis_impact:+.0f} cm: your upper body gets ahead of your hips.",
         "Start down by bumping your lead hip toward the target while your head stays behind the ball "
         "until after impact.",
         "Push an alignment stick into the ground just outside your lead hip. Make slow rehearsals where "
         "your hip brushes it before your arms come down, then half and 3/4 swings with a ball.",
         "head at impact within +5 cm, and pelvis at least +5 cm toward the target", "head_impact"),
    Rule("head_sway", 1, "faceon", ("head_top",),
         lambda m: _over(-m["head_top"], T["head_away_cm"][1], 5),
         "Turn, don't slide, in the backswing",
         "At the top your head has moved {head_top_abs:.0f} cm away from the target, while your pelvis "
         "moved {pelvis_top:+.0f} cm.",
         "Turn your trail hip behind you, as if turning inside a barrel; your head stays over the ball.",
         "Stick in the ground just outside your trail hip: make backswings that turn without touching it, "
         "watching that your head (or its shadow) stays put.",
         "head at the top within 5 cm of address", "head_top"),
    Rule("no_weight_shift", 1, "faceon", ("pelvis_impact",),
         lambda m: (T["pelvis_impact_cm"][0] - m["pelvis_impact"]) / 5
         if m["pelvis_impact"] < T["pelvis_impact_cm"][0] else None,
         "Get your weight to your lead side",
         "At impact your pelvis is only {pelvis_impact:+.0f} cm toward the target.",
         "Your lead hip moves toward the target first in the downswing, then turns.",
         "Step drill: start with your feet together, and step toward the target with your lead foot as you "
         "start down.",
         "pelvis at least +5 cm toward the target at impact", "pelvis_impact"),
    Rule("reverse_tilt", 1, "faceon", ("spine_impact",),
         lambda m: (T["spine_impact_deg"] - m["spine_impact"]) / 4
         if m["spine_impact"] < T["spine_impact_deg"] else None,
         "Keep your spine tilted away from the target at impact",
         "At impact your spine leans {spine_impact_abs:.0f} deg toward the target; a good impact has it "
         "tilted a few degrees away.",
         "Trail shoulder lower than lead at impact: your chest stays behind the ball.",
         "Set up with a little extra tilt (trail shoulder lower) and hit 3/4 shots keeping it through impact.",
         "spine tilt at impact 0 deg or more (away from the target)", "spine_impact"),
    Rule("head_dip", 2, "dtl", ("head_drop",),
         lambda m: _over(-m["head_drop"], T["head_drop_cm"], 4),
         "Keep your height in the downswing",
         "Your head drops {head_drop_abs:.0f} cm below address in the downswing ({head_up_impact:+.0f} cm "
         "vs address at impact).",
         "Feel taller as you start down: push the ground away with your legs instead of squatting into it.",
         "Half swings feeling your head stay level; check it on video against the address line.",
         "head no more than 4 cm below address in the downswing", "head_drop"),
    Rule("stand_up", 2, "dtl", ("head_rise",),
         lambda m: _over(m["head_rise"], T["head_rise_cm"], 4),
         "Stay in your posture through impact",
         "Your head rises {head_rise:.0f} cm from its low point to impact.",
         "Keep your chest over the ball and your hips back through impact: let your arms extend, not your body.",
         "Set a golf bag just behind your backside at address and keep touching it through impact.",
         "head rising no more than 4 cm into impact", "head_rise"),
    Rule("plane_under", 3, "dtl", ("plane_under", "plane_over", "plane_frames"),
         lambda m: (m["plane_under"] / max(1, m["plane_frames"]) * 2
                    if m["plane_under"] >= T["plane_frames"] and m["plane_under"] >= m["plane_over"] else None),
         "Get the club out in front of you in the downswing",
         "From P5 to impact the clubhead is under the plane (behind you, stuck) on {plane_under:.0f} of "
         "{plane_frames:.0f} frames.",
         "Hands work down in front of your chest; at P6 the clubhead is in line with or just outside your hands.",
         "Pump drill: swing down to P6 (shaft parallel to the ground), stop and check the clubhead isn't "
         "behind your hands, then go back up and hit.",
         "no downswing frames under the plane", "plane_under", cm=False),
    Rule("plane_over", 3, "dtl", ("plane_under", "plane_over", "plane_frames"),
         lambda m: (m["plane_over"] / max(1, m["plane_frames"]) * 2
                    if m["plane_over"] >= T["plane_frames"] and m["plane_over"] > m["plane_under"] else None),
         "Shallow the club as you start down",
         "From P5 to impact the clubhead is over the plane (steep, over the top) on {plane_over:.0f} of "
         "{plane_frames:.0f} frames.",
         "Start down with your lower body and let the club drop behind your hands.",
         "Headcover just outside and beyond the ball: swing without hitting it.",
         "no downswing frames over the plane", "plane_over", cm=False),
    Rule("slow_backswing", 4, "faceon", ("backswing_s", "top_src"),
         lambda m: _over(m["backswing_s"], T["backswing_s"], 0.3) if m["top_src"] != "hands" else None,
         "Make your backswing one smooth move",
         "Your backswing takes {backswing_s:.2f} s; most good swings take about 0.7-1.0 s.",
         "One smooth count back instead of a slow lift.",
         "Swing to a metronome: takeaway on beat 1, top on beat 3, impact on beat 4.",
         "backswing 1.1 s or less", "backswing_s", cm=False),
    Rule("tempo_ratio", 4, "faceon", ("tempo_ratio", "top_src"),
         lambda m: (None if m["top_src"] == "hands" else
                    (T["tempo_ratio"][0] - m["tempo_ratio"]) / 0.5 if m["tempo_ratio"] < T["tempo_ratio"][0] else
                    (m["tempo_ratio"] - T["tempo_ratio"][1]) / 0.5 if m["tempo_ratio"] > T["tempo_ratio"][1]
                    else None),
         "Even out your tempo",
         "Your backswing:downswing ratio is {tempo_ratio:.1f}:1 ({backswing_s:.2f} s / {downswing_s:.2f} s); "
         "most good swings are close to 3:1.",
         "Same rhythm every swing: unhurried back, no pause, then let it go.",
         "Swing to a metronome: takeaway on beat 1, top on beat 3, impact on beat 4.",
         "ratio between 2.2 and 3.8", "tempo_ratio", cm=False),
]
BY_ID = {r.id: r for r in RULES}
TIER_NAME = {1: "pivot", 2: "height", 3: "swing plane", 4: "tempo"}
KEEP = Rule("keep_going", 9, "any", (), lambda m: None,
            "Nothing stands out: keep doing what you're doing",
            "Your numbers are inside every range this tool checks for this view.",
            "Keep the same feels; film the other view (face-on or down the line) to check the rest.",
            "Film 5 swings next session and check they all look like this one.",
            "-", "")


def _measurable(r: Rule, m: dict) -> bool:
    if r.view not in (m.get("view"), "any"):
        return False
    if any(k not in m for k in r.needs):
        return False
    return not (r.cm and m.get("unit") != "cm")


def evaluate(m: dict) -> list[tuple[Rule, float]]:
    """Rules that fire on these metrics, best focus first (tier, then severity)."""
    out = []
    for r in RULES:
        if _measurable(r, m):
            s = r.severity(m)
            if s is not None and s > 0:
                out.append((r, float(s)))
    return sorted(out, key=lambda rs: (rs[0].tier, -rs[1]))


# --------------------------------------------------------------------------- history

def clip_date(path: Path) -> str:
    """When the clip was filmed (container creation_time), else the file's mtime. ISO 8601, UTC."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=creation_time",
                              "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True,
                             timeout=20).stdout.strip()
        if out:
            return datetime.fromisoformat(out.replace("Z", "+00:00")).astimezone(timezone.utc).isoformat()
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()


def load_history(folder: Path) -> list[dict]:
    p = folder / HISTORY
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a hand-edited or truncated line shouldn't stop the coach
    return out


def save_history(folder: Path, entries: list[dict]) -> None:
    entries = sorted(entries, key=lambda e: e.get("date", ""))
    (folder / HISTORY).write_text("".join(json.dumps(e, separators=(",", ":")) + "\n" for e in entries))


# --------------------------------------------------------------------------- the tip

@dataclass
class Tip:
    rule: str
    tier: str
    title: str
    why: str
    feel: str
    drill: str
    fixed_when: str
    status: str  # "new", "ongoing", "on target n/3", "done: <previous>"
    confidence: str  # "ok" or "low"
    notes: list[str] = field(default_factory=list)
    also: list[str] = field(default_factory=list)  # other rules that fired, by title
    trend: list[tuple[str, float]] = field(default_factory=list)  # (date, value of the focus metric)

    def lines(self, unit: str = "cm") -> list[str]:
        out = [f"ONE THING TO WORK ON ({self.tier}; {self.status})", f"  {self.title}"]
        if self.why:
            out.append(f"  why:   {self.why}")
        out += [f"  feel:  {self.feel}", f"  drill: {self.drill}"]
        if self.fixed_when != "-":
            out.append(f"  done when: {self.fixed_when}")
        if len(self.trend) > 1:
            pts = " -> ".join(f"{v:+.1f}" for _, v in self.trend[-5:])
            out.append(f"  trend ({len(self.trend)} clips, oldest first): {pts}")
        if self.also:
            out.append(f"  also seen: {'; '.join(self.also)}")
        if self.confidence != "ok":
            out.append(f"  confidence: low ({'; '.join(self.notes)})")
        elif self.notes:
            out.append(f"  notes: {'; '.join(self.notes)}")
        return out


def _fmt(r: Rule, m: dict) -> str:
    vals = dict(m)
    vals.update({f"{k}_abs": abs(v) for k, v in m.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    try:
        return r.why.format(**vals)
    except (KeyError, ValueError):
        return ""


def coach(clip: Path, tracks: dict, *, record: bool = True, date: str | None = None) -> tuple[Tip | None, dict]:
    """The tip for this clip and the report dict (also written next to the clip as .report.json)."""
    m, notes = metrics_from(tracks)
    if not m.get("view"):
        return None, {}
    return advise(clip, m, notes, record=record, date=date)


def advise(clip: Path, m: dict, notes: list[str], *, record: bool = True,
           date: str | None = None) -> tuple[Tip, dict]:
    """Pick the focus for metrics m, given the history next to the clip."""
    view = m["view"]
    fired = evaluate(m)
    date = date or clip_date(clip)
    folder = clip.parent
    hist = [e for e in load_history(folder) if e.get("clip") != clip.name]
    before = sorted((e for e in hist if e.get("view") == view and e.get("date", "") < date),
                    key=lambda e: e["date"])
    fired_ids = [r.id for r, _ in fired]

    focus, status = (fired[0][0] if fired else KEEP), "new"
    sev = {r.id: s for r, s in fired}
    prev = next((e.get("focus") for e in reversed(before) if e.get("focus") in BY_ID), None)
    if prev is not None and _measurable(BY_ID[prev], m):
        p = BY_ID[prev]
        if prev in sev:
            top_r, top_s = fired[0]
            if p is top_r or (p.tier == top_r.tier and sev[prev] >= STICK_RATIO * top_s) or p.tier < top_r.tier:
                focus, status = p, "ongoing"
            else:
                status = f"new: bigger than your last focus ({p.title.lower()})"
        else:
            streak = 1  # clips in a row (this one included) where the old focus held
            for e in reversed(before):
                if prev in e.get("fired", []) or not _measurable(p, e.get("metrics", {})):
                    break
                streak += 1
            done = (f"last focus done ({p.title.lower()}, {streak} clips on target)" if streak >= STICK_CLIPS
                    else f"last focus on target {streak}/{STICK_CLIPS} ({p.title.lower()})")
            status = f"new; {done}" if fired else done
    low = any("estimated" in n or "pixels" in n or "no scale" in n for n in notes)
    trend = []
    if focus.key:
        trend = [(e["date"], e["metrics"][focus.key]) for e in before if focus.key in e.get("metrics", {})]
        if focus.key in m:
            trend.append((date, m[focus.key]))
    tip = Tip(rule=focus.id, tier=TIER_NAME.get(focus.tier, "maintenance"), title=focus.title,
              why=_fmt(focus, m) if focus is not KEEP else focus.why, feel=focus.feel, drill=focus.drill,
              fixed_when=focus.fixed_when, status=status, confidence="low" if low else "ok", notes=notes,
              also=[r.title for r, _ in fired if r is not focus][:3], trend=trend)
    report = {"clip": clip.name, "date": date, "view": view, "metrics": m,
              "fired": [{"rule": r.id, "tier": r.tier, "severity": round(s, 2)} for r, s in fired],
              "tip": asdict(tip), "thresholds": THRESH}
    if record:
        hist.append({"clip": clip.name, "date": date, "view": view, "metrics": m, "fired": fired_ids,
                     "focus": focus.id if focus is not KEEP else "keep_going"})
        save_history(folder, hist)
        clip.with_name(clip.stem + ".report.json").write_text(json.dumps(report, indent=2, default=str))
    return tip, report

"""Render options shared by the CLI and the app: one field per command-line flag."""

from __future__ import annotations

from dataclasses import dataclass, field, fields

from . import render

VIEWS = ("auto", "dtl", "faceon")


@dataclass
class RenderOptions:
    output: str | None = None  # output video path (default: next to the clip, by mode)
    view: str = "auto"  # "auto" picks face-on or down-the-line from the pose when no mode is given

    # modes
    head: bool = False  # down the line: head movement HUD
    club: bool = False  # down the line: shaft/clubhead + swing plane
    faceon: bool = False  # face-on body analysis
    no_trace: bool = False  # skip the ball tracer
    shorts: bool = False  # 1080x1920 output for YouTube Shorts / Reels

    # ball tracer
    repick: bool = False
    points: list[tuple[float, float]] | None = None  # apex/landing (+shape) as frame fractions
    color: str = "red"
    flight_time: float = 6.0
    apex_at: float = 0.3
    smooth: float = 1.0
    tail: float = 0.0
    hold: float = 1.5
    keep_length: bool = False

    # club tracker
    fix_club: bool = False
    retrack_club: bool = False

    # measurement
    height_cm: float | None = None
    impact_frame: int | None = None
    top_frame: int | None = None

    # coach
    coach: bool = True  # pick one thing to work on (and record it in history.jsonl)
    tip_card: bool = False  # append the tip as an end card to the video

    # output
    replay_speed: float = 0.25
    width: int | None = None
    crf: int = 18
    preset: str = "fast"

    extra: dict = field(default_factory=dict)  # room for app-only settings; ignored by the pipeline

    @classmethod
    def from_namespace(cls, ns) -> "RenderOptions":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in vars(ns).items() if k in names})

    @property
    def any_mode(self) -> bool:
        """Whether the user asked for a specific analysis (otherwise the view decides)."""
        return self.head or self.club or self.faceon or self.no_trace

    def normalise(self) -> "RenderOptions":
        """Implied flags, then validate. Raises ValueError with a message for the user."""
        if self.fix_club or self.retrack_club:
            self.club = True
        if self.faceon:
            if self.head or self.club:
                raise ValueError("--faceon can't be combined with --head or --club "
                                 "(those are for down-the-line clips)")
            self.no_trace = True
        self.validate()
        return self

    def validate(self) -> None:
        if self.view not in VIEWS:
            raise ValueError(f"--view must be one of {', '.join(VIEWS)}")
        if self.points is not None and len(self.points) < 2:
            raise ValueError("--points needs at least two points (apex and landing)")
        if self.points is not None and not all(0 <= x <= 1 and 0 <= y <= 1 for x, y in self.points):
            raise ValueError("--points are fractions of the frame, 0..1")
        if self.color not in render.COLORS:
            raise ValueError(f"--color must be one of {', '.join(sorted(render.COLORS))}")
        if not 0.05 <= self.apex_at <= 0.95:
            raise ValueError("--apex-at must be between 0.05 and 0.95")
        if not 0 <= self.tail < 1:
            raise ValueError("--tail must be in [0, 1)")
        if self.smooth < 0:
            raise ValueError("--smooth must be >= 0")
        if self.flight_time <= 0:
            raise ValueError("--flight-time must be positive")
        if self.width is not None and self.width < 2:
            raise ValueError("--width must be at least 2")
        if self.top_frame is not None and not self.faceon:
            raise ValueError("--top-frame only works with --faceon")
        if self.no_trace and not (self.head or self.club or self.faceon):
            raise ValueError("--no-trace leaves nothing to draw without --head, --club or --faceon")
        if not 0 <= self.replay_speed < 1:
            raise ValueError("--replay-speed must be in [0, 1)")
        if self.height_cm is not None and not 100 <= self.height_cm <= 230:
            raise ValueError("--height-cm should be your height in cm, e.g. 178")

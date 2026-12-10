"""User settings that apply to every clip, e.g. your height (sets the cm scale face-on).

Stored as TOML at $XDG_CONFIG_HOME/swingtracer/config.toml (default ~/.config/...).
Command-line flags win over the file. Save a value with --remember, e.g.
    swingtracer CLIP.mp4 --faceon --height-cm 183 --remember
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

KEYS = {"height_cm": float}  # setting -> type; only these are read or written


def path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "swingtracer" / "config.toml"


def load(p: Path | None = None) -> dict:
    p = p or path()
    if not p.exists():
        return {}
    try:
        raw = tomllib.loads(p.read_text())
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"{p} isn't valid TOML ({e}); fix or delete it") from None
    out = {}
    for k, typ in KEYS.items():
        if k in raw:
            try:
                out[k] = typ(raw[k])
            except (TypeError, ValueError):
                raise ValueError(f"{p}: {k} should be a {typ.__name__}, got {raw[k]!r}") from None
    return out


def save(values: dict, p: Path | None = None) -> Path:
    """Merge values into the file (unknown keys are refused, existing ones kept)."""
    p = p or path()
    bad = set(values) - set(KEYS)
    if bad:
        raise ValueError(f"unknown setting(s): {', '.join(sorted(bad))}")
    cur = load(p)
    cur.update({k: KEYS[k](v) for k, v in values.items() if v is not None})
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(f"{k} = {v!r}\n" for k, v in sorted(cur.items())))
    return p


def apply(opts, cfg: dict) -> list[str]:
    """Fill options the user didn't pass from the config. Returns what was filled, for the log."""
    used = []
    if opts.height_cm is None and "height_cm" in cfg:
        opts.height_cm = cfg["height_cm"]
        used.append(f"height {cfg['height_cm']:g} cm")
    return used

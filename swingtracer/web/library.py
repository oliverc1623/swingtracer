"""The clips folder as the app sees it: source clips, their outputs and sidecars, and
cached frames for scrubbing.

Every path the app touches goes through Library.clip(), which only accepts the name of
a video directly inside the clips folder.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2

from .. import video

VIDEO_EXT = {".mp4", ".mov", ".m4v"}
SIDECARS = (".pose.json", ".club.json", ".tracer.json", ".report.json")
PROXY_LONG = 960  # long side of the scrubbing frames, px


def cache_root() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "swingtracer"


@dataclass
class Clip:
    name: str
    path: Path

    @property
    def stem(self) -> str:
        return self.path.stem

    def sidecar(self, ext: str) -> Path:
        return self.path.with_name(self.stem + ext)

    def read_json(self, ext: str) -> dict | None:
        p = self.sidecar(ext)
        try:
            return json.loads(p.read_text()) if p.exists() else None
        except (OSError, json.JSONDecodeError):
            return None

    def key(self) -> str:
        """Cache key: changes when the file is replaced."""
        st = self.path.stat()
        return f"{self.stem}-{st.st_size}-{int(st.st_mtime)}"


class Library:
    def __init__(self, folder: Path):
        self.folder = Path(folder).expanduser().resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        self._proxies: dict[str, "Proxy"] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ listing

    def _videos(self) -> list[Path]:
        return sorted(p for p in self.folder.iterdir()
                      if p.is_file() and p.suffix.lower() in VIDEO_EXT and not p.name.startswith("."))

    def sources(self) -> list[Clip]:
        """Clips you filmed: every video that isn't another video's output (STEM_something.mp4)."""
        vids = self._videos()
        stems = {p.stem for p in vids}
        out = []
        for p in vids:
            if any(p.stem.startswith(s + "_") for s in stems if s != p.stem):
                continue
            out.append(Clip(p.name, p))
        return out

    def outputs(self, clip: Clip) -> list[Path]:
        """Renders and stills made from a clip, newest first."""
        pre = clip.stem + "_"
        found = [p for p in self.folder.iterdir()
                 if p.is_file() and p.name.startswith(pre) and p.suffix.lower() in VIDEO_EXT | {".jpg"}]
        return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)

    def clip(self, name: str) -> Clip:
        """The clip called `name`, or KeyError. Names with a path in them are refused."""
        if not name or "/" in name or "\\" in name or name.startswith("."):
            raise KeyError(name)
        p = (self.folder / name).resolve()
        if p.parent != self.folder or not p.is_file() or p.suffix.lower() not in VIDEO_EXT:
            raise KeyError(name)
        return Clip(p.name, p)

    def media(self, name: str) -> Path:
        """A file in the clips folder that the page may load (renders, stills)."""
        if not name or "/" in name or "\\" in name or name.startswith("."):
            raise KeyError(name)
        p = (self.folder / name).resolve()
        if p.parent != self.folder or not p.is_file() or p.suffix.lower() not in VIDEO_EXT | {".jpg"}:
            raise KeyError(name)
        return p

    def unique_name(self, name: str) -> str:
        base = Path(Path(name).name)  # drop any directories the browser sent
        stem = "".join(c if c.isalnum() or c in "-_~." else "_" for c in base.stem).strip("._") or "clip"
        ext = base.suffix.lower() if base.suffix.lower() in VIDEO_EXT else ".mp4"
        cand, n = f"{stem}{ext}", 2
        while (self.folder / cand).exists():
            cand, n = f"{stem}-{n}{ext}", n + 1
        return cand

    # ------------------------------------------------------------------ frames

    def proxy(self, clip: Clip) -> "Proxy":
        with self._lock:
            key = clip.key()
            px = self._proxies.get(key)
            if px is None:
                px = self._proxies[key] = Proxy(clip, cache_root() / "frames" / key)
            return px

    def thumbnail(self, clip: Clip) -> Path:
        out = cache_root() / "thumbs" / f"{clip.key()}.jpg"
        if out.exists():
            return out
        info = video.probe(str(clip.path))
        w = 480 if info.width >= info.height else 270
        frame = grab(info, info.duration * 0.15, w)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.jpg")
        cv2.imwrite(str(tmp), frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        tmp.replace(out)
        return out


def grab(info: video.VideoInfo, t: float, width: int):
    """One display-ready frame at time t (seeks, so it's quick on long 4K clips)."""
    import numpy as np
    w, h = video.scaled_size(info, width)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{max(0.0, t):.3f}", "-i", info.path, "-an",
           "-frames:v", "1", "-vf", video._filter_chain(info, w, h), "-f", "rawvideo", "-"]
    buf = subprocess.run(cmd, capture_output=True, timeout=60).stdout
    if len(buf) < w * h * 3:
        raise RuntimeError(f"couldn't read a frame of {Path(info.path).name}")
    return np.frombuffer(buf[:w * h * 3], np.uint8).reshape(h, w, 3)


class Proxy:
    """Every frame of a clip as a small JPEG, decoded once in the background (with the same
    HDR tone-mapping and rotation as the renders), so scrubbing is instant and exact."""

    def __init__(self, clip: Clip, folder: Path):
        self.clip, self.folder = clip, folder
        self.info = video.probe(str(clip.path))
        self.total = self.info.nb_frames or round(self.info.duration * self.info.fps_float)
        self.count = 0
        self.done = (folder / "done").exists()
        if self.done:
            self.count = self.total = int((folder / "done").read_text())
        self.error: str | None = None
        self._started = False
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._started or self.done:
                return
            self._started = True
        threading.Thread(target=self._run, daemon=True, name=f"frames-{self.clip.stem}").start()

    def _run(self) -> None:
        try:
            if self.folder.exists():
                shutil.rmtree(self.folder)
            self.folder.mkdir(parents=True)
            info = self.info
            w = PROXY_LONG if info.width >= info.height else round(PROXY_LONG * info.width / info.height)
            for i, f in enumerate(video.read_frames(info, w)):
                cv2.imwrite(str(self.folder / f"{i:05d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 85])
                self.count = i + 1
            self.total = self.count
            (self.folder / "done").write_text(str(self.count))
            self.done = True
        except Exception as e:  # noqa: BLE001  reported to the page
            self.error = str(e)

    def frame(self, i: int) -> Path | None:
        """Path of frame i if it's decoded yet."""
        if 0 <= i < self.count or self.done:
            p = self.folder / f"{i:05d}.jpg"
            return p if p.exists() else None
        return None

    def status(self) -> dict:
        return {"count": self.count, "total": self.total, "done": self.done, "error": self.error,
                "fps": self.info.fps_float, "width": self.info.width, "height": self.info.height}

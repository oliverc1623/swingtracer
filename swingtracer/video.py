"""ffmpeg-based decode/encode pipes.

Phone clips are often 10-bit HEVC, HDR (HLG or PQ) and carry a rotation flag.
OpenCV's VideoCapture handles none of that reliably, so all decoding goes
through ffmpeg: it autorotates, tonemaps HDR -> SDR BT.709, and hands us
bgr24 frames over a pipe. Frames are delivered exactly as stored
(-fps_mode passthrough), so frame index i here == ffprobe frame n.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterator

import numpy as np

HDR_TRANSFERS = {"arib-std-b67", "smpte2084"}  # HLG, PQ


@dataclass
class VideoInfo:
    path: str
    width: int  # display width (after rotation)
    height: int  # display height (after rotation)
    fps: Fraction
    nb_frames: int | None
    duration: float
    rotation: int
    hdr: bool
    has_audio: bool

    @property
    def fps_float(self) -> float:
        return float(self.fps)


def _parse_rate(s: str | None) -> Fraction | None:
    """'30000/1001' -> Fraction; None for missing, '0/0' or garbage."""
    try:
        num, _, den = (s or "").partition("/")
        f = Fraction(int(num), int(den or 1))
        return f if f > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def _pick_fps(v: dict, nb_frames: int | None, duration: float) -> Fraction:
    """Frame rate to time frames by.

    Frames are decoded with passthrough (no dup/drop), so what matters for
    audio sync is the *average* rate. Phones often record variable frame rate,
    where r_frame_rate can be far from the real average. Keep the tidy
    nominal rate when the two agree within 1%, else trust the average.
    """
    r = _parse_rate(v.get("r_frame_rate"))
    avg = _parse_rate(v.get("avg_frame_rate"))
    if avg is None and nb_frames and duration > 0:
        avg = Fraction(nb_frames / duration).limit_denominator(1001)
    if r and avg:
        return r if abs(float(r) / float(avg) - 1) <= 0.01 else avg.limit_denominator(1001)
    return r or (avg.limit_denominator(1001) if avg else Fraction(30))


def probe(path: str) -> VideoInfo:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
        check=True, capture_output=True, text=True,
    ).stdout
    data = json.loads(out)
    v = next(s for s in data["streams"] if s["codec_type"] == "video")
    has_audio = any(s["codec_type"] == "audio" for s in data["streams"])

    rotation = 0
    for sd in v.get("side_data_list", []):
        if "rotation" in sd:
            rotation = int(sd["rotation"])
    if "rotate" in v.get("tags", {}):  # older ffmpeg/containers
        rotation = -int(v["tags"]["rotate"])

    w, h = int(v["width"]), int(v["height"])
    if rotation % 180 != 0:
        w, h = h, w

    nb = v.get("nb_frames")
    duration = float(data["format"].get("duration", 0.0) or 0.0)
    fps = _pick_fps(v, int(nb) if nb else None, duration)
    return VideoInfo(
        path=path, width=w, height=h, fps=fps,
        nb_frames=int(nb) if nb else None,
        duration=duration,
        rotation=rotation,
        hdr=v.get("color_transfer") in HDR_TRANSFERS,
        has_audio=has_audio,
    )


def scaled_size(info: VideoInfo, width: int | None) -> tuple[int, int]:
    """Output size for a target width, keeping aspect; both dimensions even (yuv420p)."""
    width = min(width or info.width, info.width)
    width -= width % 2
    if width < 2:
        raise ValueError("width must be at least 2")
    h = max(2, int(round(info.height * width / info.width / 2)) * 2)
    return width, h


def _filter_chain(info: VideoInfo, w: int, h: int) -> str:
    if info.hdr:
        # Resize while still in the source space, then linearize, tonemap, and
        # re-encode as BT.709 SDR. Resizing first keeps the float stages cheap.
        return (
            f"zscale=w={w}:h={h}:t=linear:npl=100,format=gbrpf32le,"
            "zscale=p=bt709,tonemap=hable:desat=0,"
            "zscale=t=bt709:m=bt709:r=tv,format=bgr24"
        )
    return f"scale={w}:{h}:flags=area,format=bgr24"


def read_frames(info: VideoInfo, width: int | None = None, stride: int = 1) -> Iterator[np.ndarray]:
    """Yield display-oriented, SDR BGR frames, optionally downscaled to `width`.

    With stride > 1 only every stride-th source frame is returned (yielded
    frame i is source frame i*stride). Raises RuntimeError if ffmpeg fails
    or produces no frames, so a broken decode never looks like a short clip.
    """
    w, h = scaled_size(info, width)
    vf = _filter_chain(info, w, h)
    if stride > 1:
        vf = f"select='not(mod(n\\,{stride}))',{vf}"
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", info.path, "-an",
        "-fps_mode", "passthrough",
        "-vf", vf,
        "-f", "rawvideo", "-",
    ]
    frame_bytes = w * h * 3
    # stderr to a temp file: a pipe could fill up and deadlock ffmpeg.
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=frame_bytes)
        count, finished = 0, False
        try:
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    finished = True
                    break
                count += 1
                yield np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
        finally:
            proc.stdout.close()
            if not finished:  # consumer stopped early: not an error
                proc.kill()
            rc = proc.wait()
        if finished and (rc != 0 or count == 0):
            err.seek(0)
            msg = err.read().decode(errors="replace").strip()[-2000:]
            raise RuntimeError(f"ffmpeg decode failed (exit {rc}, {count} frames)"
                               + (f":\n{msg}" if msg else ""))


class Writer:
    """Pipe BGR frames into ffmpeg -> H.264 SDR BT.709, muxing the source audio."""

    def __init__(self, out_path: str, info: VideoInfo, size: tuple[int, int],
                 crf: int = 18, preset: str = "fast"):
        w, h = size
        cmd = [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
            "-r", str(info.fps), "-i", "-",
        ]
        if info.has_audio:
            # Pad the audio with silence to the video's length: with a freeze or slow-mo replay the
            # video outlasts the source audio, and YouTube Shorts / Instagram cut the video off
            # where the audio ends. apad is endless, so -shortest ends the file with the video.
            cmd += ["-i", info.path, "-map", "0:v", "-map", "1:a:0",
                    "-af", "apad", "-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd += [
            # rawvideo RGB -> YUV defaults to the BT.601 matrix; force BT.709.
            "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
            "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-color_range", "tv", "-movflags", "+faststart",
            out_path,
        ]
        self.size = size
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[:2] != (self.size[1], self.size[0]):
            raise ValueError(f"frame is {frame.shape[1]}x{frame.shape[0]}, writer expects "
                             f"{self.size[0]}x{self.size[1]}")
        try:
            self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError:
            rc = self.proc.wait()
            raise RuntimeError(f"ffmpeg encoder exited early (exit {rc}); see its message above") from None

    def close(self) -> None:
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg encode failed (exit {rc}); see its message above")

"""swingtracer serve: the local web app (FastAPI on 127.0.0.1, one static page).

Everything runs on this Mac: the page talks to this server, which runs the same pipeline
as the CLI. Interactive steps the CLI does in OpenCV windows (the tracer's apex and
landing, fixing the clubhead) are clicks on frames in the page, sent along with the
render request.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import webbrowser
from dataclasses import asdict, fields
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .. import coach, config, pipeline, video
from .. import view as viewmod
from ..options import RenderOptions
from .jobs import Job, Runner
from .library import Clip, Library

STATIC = Path(__file__).parent / "static"
# Options the page may set. Output paths, tracer --points and app extras are the server's.
OPTION_FIELDS = {f.name for f in fields(RenderOptions)} - {"output", "extra", "points"}
HEADER = "x-swingtracer"  # required on every write: a page on another site can't send it without CORS


def create_app(folder: Path, port: int = 8765) -> FastAPI:
    lib = Library(folder)
    runner = Runner()
    app = FastAPI(title="swingtracer", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.lib, app.state.runner = lib, runner
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}", "testserver"}
    dates: dict[str, str] = {}

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # Only this machine's browser: refuse other Host names (DNS rebinding) and writes
        # without the app's header (cross-site form posts).
        if request.headers.get("host") not in hosts:
            return JSONResponse({"detail": "bad host"}, status_code=403)
        if request.method not in ("GET", "HEAD") and request.headers.get(HEADER) != "1":
            return JSONResponse({"detail": "missing app header"}, status_code=403)
        return await call_next(request)

    def get_clip(name: str) -> Clip:
        try:
            return lib.clip(name)
        except KeyError:
            raise HTTPException(404, f"no clip called {name!r} in {lib.folder}") from None

    def clip_date(c: Clip) -> str:
        k = c.key()
        if k not in dates:
            dates[k] = coach.clip_date(c.path)
        return dates[k]

    def clip_view(c: Clip) -> dict:
        rep = c.read_json(".report.json")
        if rep and rep.get("view"):
            return {"view": rep["view"], "source": "report"}
        pose = c.read_json(".pose.json")
        if pose and pose.get("lm"):
            v, score, sure = viewmod.classify(pose)
            return {"view": v, "source": "pose", "score": score, "sure": sure}
        return {"view": None, "source": None}

    def summary(c: Clip) -> dict:
        rep = c.read_json(".report.json") or {}
        tip = rep.get("tip") or {}
        return {"name": c.name, "date": clip_date(c), **clip_view(c),
                "tip": {k: tip.get(k) for k in ("title", "tier", "status", "rule")} if tip else None,
                "outputs": len(lib.outputs(c)), "busy": bool(runner.active(c.name))}

    # ------------------------------------------------------------------ pages

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"cache-control": "no-store"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/media/{name}")
    def media(name: str):
        try:
            return FileResponse(lib.media(name))  # supports byte ranges, so <video> can seek
        except KeyError:
            raise HTTPException(404) from None

    # ------------------------------------------------------------------ library

    @app.get("/api/library")
    def library():
        clips = sorted((summary(c) for c in lib.sources()), key=lambda s: s["date"], reverse=True)
        return {"folder": str(lib.folder), "clips": clips, "settings": config.load(),
                "jobs": [j.summary() for j in runner.active()]}

    @app.get("/api/history")
    def history():
        rules = {r.id: {"title": r.title, "key": r.key, "tier": coach.TIER_NAME.get(r.tier, ""),
                        "view": r.view} for r in coach.RULES}
        return {"entries": coach.load_history(lib.folder), "rules": rules}

    @app.get("/api/options")
    def options():
        from .. import render as render_mod
        d = asdict(RenderOptions())
        return {"defaults": {k: v for k, v in d.items() if k in OPTION_FIELDS},
                "choices": {"color": sorted(render_mod.COLORS), "view": ["auto", "dtl", "faceon"],
                            "preset": ["ultrafast", "veryfast", "fast", "medium", "slow"]}}

    @app.post("/api/clips")
    async def upload(file: UploadFile):
        if Path(file.filename or "").suffix.lower() not in {".mp4", ".mov", ".m4v"}:
            raise HTTPException(400, "only .mp4, .mov and .m4v videos")
        name = lib.unique_name(file.filename or "clip.mp4")
        dest = lib.folder / name
        tmp = lib.folder / f".{name}.part"
        try:
            with tmp.open("wb") as out:
                while chunk := await file.read(1 << 20):
                    out.write(chunk)
            video.probe(str(tmp))  # refuse files ffmpeg can't read
        except Exception as e:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            raise HTTPException(400, f"not a readable video: {e}") from None
        tmp.replace(dest)
        return summary(lib.clip(name))

    @app.get("/api/settings")
    def get_settings():
        return {"values": config.load(), "path": str(config.path())}

    @app.put("/api/settings")
    async def put_settings(request: Request):
        body = await request.json()
        vals = {}
        if body.get("height_cm") not in (None, ""):
            try:
                h = float(body["height_cm"])
            except (TypeError, ValueError):
                raise HTTPException(400, "height must be a number of cm") from None
            if not 100 <= h <= 230:
                raise HTTPException(400, "height should be in cm, between 100 and 230")
            vals["height_cm"] = h
        if vals:
            config.save(vals)
        return {"values": config.load(), "path": str(config.path())}

    # ------------------------------------------------------------------ one clip

    @app.get("/api/clips/{name}")
    def clip_detail(name: str):
        c = get_clip(name)
        info = video.probe(str(c.path))
        outs = [{"name": p.name, "kind": "image" if p.suffix.lower() == ".jpg" else "video",
                 "mtime": p.stat().st_mtime} for p in lib.outputs(c)]
        return {**summary(c), "info": {"width": info.width, "height": info.height, "fps": info.fps_float,
                                       "duration": info.duration, "hdr": info.hdr,
                                       "frames": info.nb_frames or round(info.duration * info.fps_float)},
                "tracer": c.read_json(".tracer.json"), "report": c.read_json(".report.json"),
                "has_club": c.sidecar(".club.json").exists(), "outputs": outs,
                "jobs": [j.summary() for j in runner.jobs.values() if j.clip == c.name][-5:]}

    @app.get("/api/clips/{name}/thumb.jpg")
    def thumb(name: str):
        c = get_clip(name)
        try:
            return FileResponse(lib.thumbnail(c), headers={"cache-control": "max-age=86400"})
        except RuntimeError as e:
            raise HTTPException(500, str(e)) from None

    @app.get("/api/clips/{name}/frames")
    def frames_status(name: str):
        px = lib.proxy(get_clip(name))
        px.start()
        return px.status()

    @app.get("/api/clips/{name}/frames/{i}.jpg")
    async def frame(name: str, i: int):
        px = lib.proxy(get_clip(name))
        px.start()
        for _ in range(600):  # up to a minute while the frames are being decoded
            p = px.frame(i)
            if p is not None:
                return FileResponse(p, headers={"cache-control": "max-age=3600"})
            if px.error or (px.done and i >= px.count) or i < 0:
                raise HTTPException(404, px.error or f"no frame {i}")
            await asyncio.sleep(0.1)
        raise HTTPException(503, "frames are still being decoded")

    @app.get("/api/clips/{name}/club")
    def club_track(name: str):
        from .. import club
        c = get_clip(name)
        ct, ov = club.load(c.path)
        out = {"overrides": {str(k): list(v) for k, v in ov.items()}, "track": None}
        if ct is not None:
            out["track"] = {"first": ct.first, "last": ct.last, "flag": ct.flag,
                            "head": [[x / ct.w, y / ct.h] for x, y in ct.head.tolist()],
                            "grip": [[x / ct.w, y / ct.h] for x, y in ct.grip.tolist()],
                            "checkpoints": ct.checkpoints, "top": ct.top, "impact": ct.impact}
        return out

    @app.post("/api/clips/{name}/detect")
    def detect(name: str):
        """Find the ball, impact and the start of the flight (for the tracer's picking step)."""
        c = get_clip(name)

        def run(job: Job) -> dict:
            from .. import detect as det_mod
            info = video.probe(str(c.path))
            stride = pipeline.analysis_stride(info)
            job.log("finding the ball ...")
            frames = list(video.read_frames(info, pipeline.ANALYSIS_W, stride=stride))
            h, w = frames[0].shape[:2]
            det = det_mod.detect(frames, info.fps_float / stride)
            for n in det.notes:
                job.log(f"note: {n}")
            job.log(f"ball {'found' if det.ball else 'not found'}, "
                    f"impact {'frame ' + str(det.impact_frame * stride) if det.impact_frame is not None else 'not found'}, "
                    f"{len(det.flight)} flight frames tracked")
            return {"tee": [det.ball[0] / w, det.ball[1] / h] if det.ball else None,
                    "radius": det.ball_radius / w,
                    "impact": det.impact_frame * stride if det.impact_frame is not None else None,
                    "flight": [[f * stride, x / w, y / h] for f, x, y in det.flight]}

        return runner.submit("detect", c.name, run).summary()

    @app.post("/api/clips/{name}/render")
    async def render(name: str, request: Request):
        c = get_clip(name)
        body = await request.json()
        raw = body.get("options") or {}
        unknown = set(raw) - OPTION_FIELDS
        if unknown:
            raise HTTPException(400, f"unknown options: {', '.join(sorted(unknown))}")
        try:
            opts = RenderOptions(**raw)
        except TypeError as e:
            raise HTTPException(400, str(e)) from None
        tracer, overrides = body.get("tracer"), body.get("club_overrides")
        pick_points = pick_club = None
        if tracer and tracer.get("points"):
            opts.repick = True
            pick_points = _web_pick_points(tracer, c)
        if overrides is not None:
            opts.fix_club = True
            fixed = {int(k): (float(v[0]), float(v[1])) for k, v in overrides.items()}
            pick_club = lambda frames, ct, ov: fixed  # noqa: E731
        try:
            opts.validate()
            opts.normalise()  # refuses impossible combinations now rather than in the job
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

        def run(job: Job) -> dict:
            try:
                out = pipeline.render(c.path, opts, log=job.log, progress=job.progress,
                                      pick_points=pick_points, pick_club=pick_club)
            except pipeline.NeedsInput as e:
                hint = ("pick the ball flight first: choose Tracer above the frame, find the ball, then click "
                        "the apex and the landing spot" if "apex" in str(e) else
                        "click the clubhead on the frames that are wrong first (Club tool above the frame)")
                raise RuntimeError(hint) from e
            return {"video": out.video.name, "stills": [p.name for p in out.stills], "view": out.view,
                    "tip": asdict(out.tip) if out.tip is not None else None, "report": out.report}

        return runner.submit("render", c.name, run).summary()

    # ------------------------------------------------------------------ jobs

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        j = runner.jobs.get(job_id)
        if j is None:
            raise HTTPException(404)
        return j.summary()

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str, request: Request, start: int = 0):
        j = runner.jobs.get(job_id)
        if j is None:
            raise HTTPException(404)

        async def stream():
            i = start
            while True:
                while i < len(j.events):
                    yield f"id: {i + 1}\ndata: {json.dumps(j.events[i], default=str)}\n\n"
                    i += 1
                if j.status in ("done", "error") and i >= len(j.events):
                    return
                if await request.is_disconnected():
                    return
                await asyncio.sleep(0.15)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"cache-control": "no-store"})

    return app


def _web_pick_points(tracer: dict, clip: Clip):
    """The tracer picker's result, from clicks made in the page (fractions of the frame).
    Same contract as pick.pick: analysis-frame pixels and analysis-frame indices."""
    from ..detect import find_flight
    info = video.probe(str(clip.path))
    stride = pipeline.analysis_stride(info)
    pts = [tuple(map(float, p)) for p in tracer["points"]]
    if len(pts) < 2:
        raise HTTPException(400, "click at least the apex and the landing spot")

    def pick(frames, tee, radius, impact, tracked, fps, flight_time, smooth=1.0):
        h, w = frames[0].shape[:2]
        t = (tracer["tee"][0] * w, tracer["tee"][1] * h) if tracer.get("tee") else tee
        imp = round(tracer["impact"] / stride) if tracer.get("impact") is not None else impact
        if t is None or imp is None:
            raise RuntimeError("the ball or the impact frame wasn't found: click the ball and set the impact frame")
        if tee is None or impact is None or imp != impact or abs(t[0] - tee[0]) + abs(t[1] - tee[1]) > 1:
            r = radius if radius > 0 else max(2.0, w * 0.004)
            tracked = find_flight(frames, t, r, imp, fps)  # tracked points belong to one ball + impact
        return {"tee": t, "points": [(x * w, y * h) for x, y in pts], "tracked": tracked, "impact": imp}

    return pick


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="swingtracer serve",
                                 description="Open the swingtracer app in your browser (runs on this computer only).")
    ap.add_argument("--clips", default=".", help="folder with your swing videos (default: the current folder)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    args = ap.parse_args(argv)
    import uvicorn
    folder = Path(args.clips).expanduser().resolve()
    app = create_app(folder, args.port)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"swingtracer: clips in {folder}\n  open {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")

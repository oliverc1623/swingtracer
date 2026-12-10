"""The local web app's server: what it lists, what it refuses, and how page clicks become picks.

Uses a tiny synthetic clip made with ffmpeg, so no real video is needed.
"""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from swingtracer.web import library, server  # noqa: E402

H = {"x-swingtracer": "1"}


def _clip(path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=30:duration=1",
                    "-pix_fmt", "yuv420p", str(path)], check=True)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    d = tmp_path / "clips"
    d.mkdir()
    _clip(d / "swing.mp4")
    _clip(d / "swing_traced.mp4")  # an output of swing.mp4
    (d / "swing_faceon.jpg").write_bytes(b"\xff\xd8\xff")
    (d / "swing.report.json").write_text(json.dumps({"view": "dtl", "tip": {"title": "Keep your height", "tier": "height"}}))
    (d / "notes.txt").write_text("not a video")
    return d


@pytest.fixture
def client(folder):
    return TestClient(server.create_app(folder))


def test_library_lists_sources_not_outputs(client):
    lib = client.get("/api/library").json()
    assert [c["name"] for c in lib["clips"]] == ["swing.mp4"]
    c = lib["clips"][0]
    assert c["view"] == "dtl" and c["tip"]["title"] == "Keep your height" and c["outputs"] == 2


def test_clip_detail(client):
    d = client.get("/api/clips/swing.mp4").json()
    assert d["info"]["width"] == 320 and d["info"]["frames"] == 30
    assert {o["name"] for o in d["outputs"]} == {"swing_traced.mp4", "swing_faceon.jpg"}


@pytest.mark.parametrize("path", ["/api/clips/notes.txt", "/api/clips/..%2Fclips%2Fswing.mp4", "/api/clips/.hidden.mp4",
                                  "/media/swing.report.json", "/media/..%2F..%2Fetc%2Fpasswd"])
def test_paths_outside_the_library_are_refused(client, path):
    assert client.get(path).status_code == 404


def test_writes_need_the_app_header(client):
    assert client.post("/api/clips/swing.mp4/detect").status_code == 403
    assert client.put("/api/settings", json={"height_cm": 180}).status_code == 403


def test_other_hosts_are_refused(client):
    assert client.get("/api/library", headers={"host": "evil.example:8765"}).status_code == 403


def test_media_supports_ranges(client):
    r = client.get("/media/swing_traced.mp4", headers={"range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100


def test_settings_round_trip(client, folder):
    assert client.put("/api/settings", json={"height_cm": "abc"}, headers=H).status_code == 400
    assert client.put("/api/settings", json={"height_cm": 900}, headers=H).status_code == 400
    r = client.put("/api/settings", json={"height_cm": 178}, headers=H).json()
    assert r["values"]["height_cm"] == 178.0
    assert str(folder.parent / "config") in r["path"]


def test_render_rejects_bad_options(client):
    r = client.post("/api/clips/swing.mp4/render", json={"options": {"output": "/tmp/x.mp4"}}, headers=H)
    assert r.status_code == 400 and "output" in r.json()["detail"]
    r = client.post("/api/clips/swing.mp4/render", json={"options": {"faceon": True, "head": True}}, headers=H)
    assert r.status_code == 400


def test_upload(client, folder, tmp_path):
    src = tmp_path / "My Swing (1).mov"
    _clip(src)
    with src.open("rb") as f:
        r = client.post("/api/clips", files={"file": (src.name, f, "video/quicktime")}, headers=H)
    assert r.status_code == 200 and r.json()["name"] == "My_Swing__1.mov"
    assert (folder / "My_Swing__1.mov").exists()
    with (tmp_path / "x.txt").open("w") as f:
        f.write("hi")
    with (tmp_path / "x.txt").open("rb") as f:
        assert client.post("/api/clips", files={"file": ("x.txt", f)}, headers=H).status_code == 400
    bogus = tmp_path / "fake.mp4"
    bogus.write_bytes(b"not a video")
    with bogus.open("rb") as f:
        assert client.post("/api/clips", files={"file": ("fake.mp4", f)}, headers=H).status_code == 400
    assert not list(folder.glob(".*.part")) and not (folder / "fake.mp4").exists()


def test_unique_name(folder):
    lib = library.Library(folder)
    assert lib.unique_name("swing.mp4") == "swing-2.mp4"
    assert lib.unique_name("../../evil.MP4") == "evil.mp4"


def test_frames_are_decoded_for_scrubbing(client):
    import time
    for _ in range(100):
        s = client.get("/api/clips/swing.mp4/frames").json()
        if s["done"]:
            break
        time.sleep(0.1)
    assert s["done"] and s["count"] == 30
    r = client.get("/api/clips/swing.mp4/frames/29.jpg")
    assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"
    assert client.get("/api/clips/swing.mp4/frames/30.jpg").status_code == 404


def test_web_picks_become_analysis_pixels(folder):
    """Clicks are fractions of the frame and source frame numbers; the pipeline wants
    analysis pixels and analysis frame indices (the same contract as the OpenCV picker)."""
    clip = library.Library(folder).clip("swing.mp4")
    pick = server._web_pick_points({"tee": [0.5, 0.8], "impact": 10, "points": [[0.6, 0.2], [0.7, 0.5]]}, clip)
    frames = [np.zeros((405, 720, 3), np.uint8)] * 30
    tee = (360.0, 324.0)  # what the detector found: same ball, same impact -> keep its tracked flight
    geo = pick(frames, tee, 4.0, 10, [(11, 1.0, 2.0)], 30.0, 6.0)
    assert geo["impact"] == 10 and geo["tee"] == pytest.approx(tee)
    assert geo["points"] == [pytest.approx((432.0, 81.0)), pytest.approx((504.0, 202.5))]
    assert geo["tracked"] == [(11, 1.0, 2.0)]

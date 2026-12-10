"""Background jobs: one runs at a time (renders are CPU-heavy), the rest wait in line.

A job's log lines and progress are kept as a list of events, so the page can stream
them (and pick up where it left off after a reload).
"""

from __future__ import annotations

import itertools
import queue
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Job:
    id: str
    kind: str  # "render" | "detect"
    clip: str
    fn: Callable[["Job"], dict]
    status: str = "queued"  # queued | running | done | error
    events: list[dict] = field(default_factory=list)
    result: dict | None = None
    error: str | None = None
    created: float = field(default_factory=time.time)

    def log(self, msg: str) -> None:
        self.events.append({"type": "log", "msg": str(msg)})

    def progress(self, stage: str, frac: float) -> None:
        last = self.events[-1] if self.events else None
        if last and last["type"] == "progress" and last["stage"] == stage:
            if frac < 1.0 and frac - last["frac"] < 0.01:
                return  # don't flood the stream with tiny steps
        self.events.append({"type": "progress", "stage": stage, "frac": round(float(frac), 3)})

    def summary(self) -> dict:
        return {"id": self.id, "kind": self.kind, "clip": self.clip, "status": self.status,
                "error": self.error, "result": self.result, "created": self.created}


class Runner:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self._q: queue.Queue[Job] = queue.Queue()
        self._ids = itertools.count(1)
        self._worker = threading.Thread(target=self._loop, daemon=True, name="jobs")
        self._worker.start()

    def submit(self, kind: str, clip: str, fn: Callable[[Job], dict]) -> Job:
        job = Job(f"{int(time.time())}-{next(self._ids)}", kind, clip, fn)
        self.jobs[job.id] = job
        self._q.put(job)
        return job

    def active(self, clip: str | None = None) -> list[Job]:
        return [j for j in self.jobs.values()
                if j.status in ("queued", "running") and (clip is None or j.clip == clip)]

    def _loop(self) -> None:
        while True:
            job = self._q.get()
            job.status = "running"
            job.events.append({"type": "status", "status": "running"})
            try:
                job.result = job.fn(job) or {}
                job.status = "done"
            except Exception as e:  # noqa: BLE001  any failure is shown on the page
                job.error = str(e) or type(e).__name__
                if not isinstance(e, (RuntimeError, ValueError)):
                    job.log(traceback.format_exc())
                job.status = "error"
            job.events.append({"type": "status", "status": job.status, "error": job.error,
                               "result": job.result})

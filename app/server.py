"""A demo you can play with: nine office jobs, a simulated clerk in place of the agent, and the real Distill."""

from __future__ import annotations

import json
import os
import random
import sqlite3
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from bench.clerk import clerk
from bench.unseen import JOBS
from distill.job import Job, Settings
from distill.trace import effects

from .view import code_lines, scales

ROOT = Path(__file__).resolve().parent.parent
SLIPS = 0.05
MOST_RUNS = 5_000  # of one job, until someone starts it again; every run is kept
OWN_PAGES = ("same-origin", "none")
MAX_BODY = 1_000  # bytes; the longest real request is a few words
HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "same-origin",
}
# The exported pages start with small inline scripts, so 'unsafe-inline' has to stay for scripts.
POLICY = (
    "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
)
SHOWN = ["refunds", "invoices", "leave", "expenses", "restock", "new_staff", "rooms", "parcels", "complaints"]


class Desk:
    """One job in the demo, with its clerk, its policy and its history."""

    def __init__(self, name: str):
        self.spec, self.name = JOBS[name], name
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.rng, self.changed, self.count = random.Random(7), False, 0
        self.rows: list[dict[str, Any]] = []
        self.case: Any = None
        self.job = Job(self.name, lambda _: self.case.tools, self._work, self._judge, Settings(), seed=7)

    def _work(self, task: dict[str, Any], rec: Any) -> None:
        clerk(self.case, rec, self.rng, SLIPS)

    def _judge(self, task: dict[str, Any], code: Any, person: Any) -> str:
        want = effects(self.case.truth, self.case.tools)
        return "code" if effects(code, self.case.tools) == want else "agent"

    def _next(self) -> Any:
        return self.spec.task(7_000_000 + self.count, self.spec.changed if self.changed else None)

    def run(self, n: int) -> None:
        for _ in range(n):
            self.case = self._next()
            self.count += 1
            mode = self.job.mode
            out = self.job.run(self.case.task)
            right = effects(out.calls, self.case.tools) == effects(self.case.truth, self.case.tools)
            events = [{"kind": e.kind, "text": e.text} for e in out.events]
            calls = [c.to_dict() for c in out.calls if self.case.tools.is_write(c.tool)]
            self.rows.append({
                "n": self.count, "mode": mode, "by": out.by, "right": right, "events": events,
                "task": self.case.task, "calls": [{"tool": c["tool"], "args": c["args"]} for c in calls],
                "changed": self.changed, "version": len(self.job.versions),
            })  # fmt: skip

    def view(self) -> dict[str, Any]:
        job, done = self.job, self.job.compiled
        rules = {**self.spec.rules, **(self.spec.changed if self.changed else {})}
        failed = next(
            (e["text"] for r in reversed(self.rows) for e in r["events"] if e["kind"] == "cannot compile"), ""
        )
        out = {
            **self.brief(), "policy": self.spec.policy(rules), "can_change": bool(self.spec.changed),
            "changed": self.changed, "rows": self.rows[-400:], "versions": job.versions,
            "checks": job.promotion.checks, "wrong_checks": job.promotion.wrong, "limit": job.settings.wrong,
            "progress": _progress(job), "first_runs": job.next_try, "failed": failed if not done else "",
            "code": [], "scales": [], "odd": [],
        }  # fmt: skip
        if done:
            out["code"] = code_lines(done, job.settings.doubt)
            out["scales"] = scales(done)
            out["odd"] = [
                {
                    "why": why,
                    "task": t.task,
                    "calls": [c.to_dict() for c in t.calls if done.program.tools.is_write(c.tool)],
                }
                for t, why in done.odd
            ]
        return out

    def brief(self) -> dict[str, Any]:
        by_code = [r for r in self.rows if r["by"] == "code"]
        return {
            "name": self.name, "title": self.spec.title, "mode": self.job.mode, "runs": self.count,
            "by_code": len(by_code), "wrong_by_code": sum(not r["right"] for r in by_code),
            "handed_over": sum(any(e["kind"] == "handed over" for e in r["events"]) for r in self.rows),
        }  # fmt: skip

    def save(self) -> str:
        rng = self.rng.getstate(), self.job.rng.getstate()
        return json.dumps(
            {"rows": self.rows, "changed": self.changed, "count": self.count, "rng": rng, "job": self.job.to_dict()}
        )

    def load(self, text: str) -> None:
        data = json.loads(text)
        self.rows, self.changed, self.count = data["rows"], data["changed"], data["count"]
        self.case = self._next()
        for rng, (a, b, c) in zip((self.rng, self.job.rng), data["rng"], strict=True):
            rng.setstate((a, tuple(b), c))
        self.job.restore(data["job"])


def _progress(job: Job) -> float:
    """How far the shadow test is, from 0 to 1. The money grows by a steady factor, so its logarithm is even."""
    import math

    return max(0.0, min(1.0, math.log(max(job.promotion.money, 1.0)) / math.log(job.promotion.target)))


class Store:
    """Keeps the desks in one SQLite file, so a restart loses nothing."""

    def __init__(self, path: str):
        self.path = path
        with self._open() as db:
            db.execute("create table if not exists desks (name text primary key, state text not null)")

    def _open(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def save(self, desk: Desk) -> None:
        with self._open() as db:
            db.execute("insert or replace into desks values (?, ?)", (desk.name, desk.save()))

    def load(self, desk: Desk) -> bool:
        with self._open() as db:
            row = db.execute("select state from desks where name = ?", (desk.name,)).fetchone()
        if row:
            desk.load(row[0])
        return bool(row)


class RunRequest(BaseModel):
    count: int = Field(10, ge=1, le=100)


class PolicyRequest(BaseModel):
    changed: bool


def create_app(db: str | None = None, start: dict[str, int] | None = None) -> FastAPI:
    app = FastAPI(title="Distill")

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, error: RequestValidationError) -> JSONResponse:
        # Without the input itself, which can be something JSON cannot repeat, like NaN.
        return JSONResponse({"detail": [{k: e[k] for k in ("type", "loc", "msg")} for e in error.errors()]}, 422)

    @app.middleware("http")
    async def guard(request: Request, call_next: Any) -> Response:
        size = request.headers.get("content-length", "0")
        if "transfer-encoding" in request.headers or not size.isdigit() or int(size) > MAX_BODY:
            response: Response = JSONResponse({"detail": "The request is too large."}, 413)
        elif request.method == "POST" and request.headers.get("sec-fetch-site", "same-origin") not in OWN_PAGES:
            response = JSONResponse({"detail": "Requests from other sites are not allowed."}, 403)
        else:
            response = await call_next(request)
        response.headers.update(HEADERS)
        if not request.url.path.startswith(("/docs", "/redoc")):  # those pages load from a CDN
            response.headers["Content-Security-Policy"] = POLICY
        return response

    store = Store(db or os.environ.get("DISTILL_DB", str(ROOT / "distill.db")))
    desks = {name: Desk(name) for name in SHOWN}
    # A first visit should not be an empty page.
    first = {"refunds": 40, "expenses": 130} if start is None else start
    for name, desk in desks.items():
        if not store.load(desk) and first.get(name):
            desk.run(first[name])
            store.save(desk)

    def desk(name: str) -> Desk:
        if name not in desks:
            raise HTTPException(404, "no such job")
        return desks[name]

    @app.get("/api/jobs")
    def jobs() -> list[dict[str, Any]]:
        return [d.brief() for d in desks.values()]

    @app.get("/api/jobs/{name}")
    def job(name: str) -> dict[str, Any]:
        d = desk(name)
        with d.lock:
            return d.view()

    @app.post("/api/jobs/{name}/run")
    def run(name: str, body: RunRequest) -> dict[str, Any]:
        d = desk(name)
        with d.lock:
            if d.count + body.count > MOST_RUNS:
                raise HTTPException(409, "This job has had enough runs. Start it again to go on.")
            d.run(body.count)
            store.save(d)
            return d.view()

    @app.post("/api/jobs/{name}/policy")
    def policy(name: str, body: PolicyRequest) -> dict[str, Any]:
        d = desk(name)
        if not d.spec.changed:
            raise HTTPException(409, "this policy has no second version")
        with d.lock:
            d.changed = body.changed
            store.save(d)
            return d.view()

    @app.post("/api/jobs/{name}/reset")
    def reset(name: str) -> dict[str, Any]:
        d = desk(name)
        with d.lock:
            d.reset()
            store.save(d)
            return d.view()

    pages = ROOT / "web" / "out"
    if pages.exists():
        app.mount("/", StaticFiles(directory=pages, html=True), name="web")
    return app

"""Collects the results into the one small file that the web page and the README use."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median

from .life import describe
from .prose import summary
from .unseen import JOBS, UNSEEN

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RAW = RESULTS / "raw"  # large files that the bench commands write, not kept in the repository
DOUBT = 0.05


def load(name: str):
    path = next((p for p in (RESULTS / name, RAW / name) if p.exists()), RESULTS / name)
    return json.loads(path.read_text()) if path.exists() else None


def prose() -> list[dict]:
    out = []
    for k, rows in (load("prose_test.json") or {}).items():
        always, asking = summary(rows, 1.0), summary(rows, DOUBT)
        out.append({"examples": int(k), "tasks": len(rows), "always": always, "asking": asking})
    return out


def life() -> dict:
    runs = load("life.json") or []
    jobs, total = (
        [],
        {"early": 0, "early_wrong": 0, "late": 0, "late_wrong": 0, "agent": 0, "agent_wrong": 0, "false_alarms": 0},
    )
    for name in JOBS:
        mine = [(r, describe(r)) for r in runs if r["job"] == name]
        if not mine:
            continue
        for r, d in mine:
            total["false_alarms"] += d["false_alarms"]
            for x in r["rows"]:
                before = x["i"] < r["change_at"]
                who = ("early" if before else "late") if x["by"] == "code" else "agent"
                total[who] += 1
                total[f"{who}_wrong"] += not x["right"]
        live = [d["live_from"] for _, d in mine if d["live_from"] is not None]
        alarms = [d["alarm_after"] for _, d in mine if d["alarm_after"] is not None]
        jobs.append({
            "job": name, "title": JOBS[name].title, "unseen": name in UNSEEN, "lives": len(mine), "went_live": len(live),
            "live_from": median(live) if live else None,
            "share": sum(d["by_code_when_live"] or 0 for _, d in mine if d["live_from"] is not None) / max(len(live), 1),
            "wrong_before": sum(d["wrong_by_code_before_change"] for _, d in mine),
            "wrong_after": [d["wrong_by_code_after_change"] for _, d in mine],
            "alarms": len(alarms), "alarm_after": median(alarms) if alarms else None,
        })  # fmt: skip
    return {"jobs": jobs, "total": total}


def clerk() -> list[dict]:
    rows, out = load("clerk.json") or [], []
    for slips in sorted({r["slips"] for r in rows}):
        for runs in sorted({r["runs"] for r in rows}):
            some = [r for r in rows if r["slips"] == slips and r["runs"] == runs and r["job"] != "complaints"]
            answers = [a for r in some for a in r.get("answers", [])]
            asked = sum(len(r.get("answers") or [0] * 200) for r in some)
            sure = [ok for doubt, ok in answers if doubt <= DOUBT]
            best = [ok for doubt, ok in answers if doubt < 1]
            out.append({
                "slips": slips, "runs": runs, "tries": len(some), "no_code": sum("failed" in r for r in some),
                "answered": len(sure) / asked, "wrong": sure.count(False) / max(len(sure), 1),
                "answered_never_asking": len(best) / asked, "wrong_never_asking": best.count(False) / max(len(best), 1),
            })  # fmt: skip
    return out


def first_try() -> dict:
    rows = load("unseen_first_try.json") or []
    answers = [a for r in rows for a in r.get("answers", [])]
    sure = [ok for doubt, ok in answers if doubt <= DOUBT]
    return {"tries": len(rows), "no_code": sum("failed" in r for r in rows), "asked": 200 * len(rows),
            "answered": len(sure), "wrong": sure.count(False)}  # fmt: skip


def agent() -> list[dict]:
    model = {r["job"]: r for r in load("model_code.json") or []}
    both = {r.pop("job"): r for r in load("both.json") or []}
    out = []
    for r in load("agent.json") or []:
        best = (model.get(r["job"]) or {}).get("best") or {}
        written = {k.replace(" ", "_"): best.get(k) for k in ("right", "wrong", "gave up")} if best else None
        out.append({**{k: v for k, v in r.items() if k != "source"}, "model": written, "both": both.get(r["job"])})
    return out


def main() -> None:
    data = {"agent": agent(), "prose": prose(), "life": life(), "clerk": clerk(), "first_try": first_try()}
    text = json.dumps(data, indent=1)
    (ROOT / "web" / "lib" / "results.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

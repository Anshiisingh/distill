"""Tests the text rules, and their doubt, on Microsoft's public PROSE examples.

For each task the first k examples are shown and the rest are asked. Settings were chosen on every second task
(`--part dev`); the results come from the other half (`--part test`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path as File

from distill.expr import Path
from distill.helpers import NotCovered
from distill.hole import Hole
from distill.text import learn_text


def load(folder: File) -> list[tuple[str, list[tuple[list[str], str]]]]:
    out = []
    for spec in sorted(folder.glob("Transformation.Text/*/spec.json")):
        rows = [(e["Input"], e["Output"]) for e in json.loads(spec.read_text(encoding="utf-8-sig"))["Examples"]]
        out.append((spec.parent.name, rows))
    return out


def run_task(job: tuple[str, list[tuple[list[str], str]], int]) -> dict:
    name, rows, k = job
    shown, asked = rows[:k], rows[k:]
    start = time.perf_counter()
    width = len(rows[0][0])
    sources = {Path(f"x{j}"): [r[0][j] for r in shown] for j in range(width)}
    options = learn_text([r[1] for r in shown], sources)
    seconds = time.perf_counter() - start
    out = {"task": name, "k": k, "seconds": seconds, "learned": bool(options), "answers": []}
    if options:
        hole = Hole(options)
        out["rule"] = str(hole.best)
        for inputs, want in asked:
            try:
                got, doubt = hole.decide({f"x{j}": v for j, v in enumerate(inputs)})
                out["answers"].append({"right": got == want, "doubt": doubt.share})
            except (NotCovered, TypeError, AttributeError):
                out["answers"].append({"right": None, "doubt": 1.0})
    else:
        out["answers"] = [{"right": None, "doubt": 1.0} for _ in asked]
    return out


def summary(results: list[dict], limit: float) -> dict:
    """Every task counts the same, however many questions it has."""
    acted = wrong = asked = 0.0
    for r in results:
        w = 1 / len(r["answers"])
        for a in r["answers"]:
            asked += w
            if a["right"] is not None and a["doubt"] <= limit:
                acted += w
                wrong += w * (not a["right"])
    return {"tasks": len(results), "answered": acted / asked, "wrong": wrong / acted if acted else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=File)
    ap.add_argument("--part", choices=["dev", "test"], default="dev")
    ap.add_argument("--out", type=File)
    args = ap.parse_args()
    tasks = load(args.folder)[0 if args.part == "dev" else 1 :: 2]
    everything = {}
    with ProcessPoolExecutor() as pool:
        for k in (1, 2, 3, 4):
            jobs = [(n, rows, k) for n, rows in tasks if len(rows) > k]
            results = list(pool.map(run_task, jobs))
            everything[k] = results
            line = [f"k={k} tasks={len(results)} learned={sum(r['learned'] for r in results)}"]
            for limit in (1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.0):
                s = summary(results, limit)
                line.append(f"≤{limit}: {s['answered']:.0%} answered, {s['wrong']:.1%} wrong")
            print("\n   ".join(line), f"\n   slowest {max(r['seconds'] for r in results):.1f}s", file=sys.stderr)
    if args.out:
        args.out.write_text(json.dumps(everything, indent=1))


if __name__ == "__main__":
    main()

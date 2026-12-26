"""The other way to get code from past runs: ask a language model to write it.

The model sees the same recorded runs as Distill. Its code is tried on those runs, and it gets up to two chances
to repair what does not match. Then both are tested on new tasks. Start the server with a context of at least
12,000 tokens per slot.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from distill.compiler import recorded
from distill.trace import Call, Recorder, Toolbox, Trace, effects

from .agent import chat
from .unseen import JOBS

ASK = """Below are {n} runs of an assistant that does the same office job again and again. Each run shows the task, what the
assistant looked up and what it did.

Write a Python function `run(task, tools)` that does this job for any new task. Call tools as methods with keyword
arguments, for example `tools.{example}(...)`. Tools that look something up return plain dicts. Work out the rules from
the runs. Use only the standard library. If a task does not fit the rules you found, raise ValueError.
Reply with one Python code block and nothing else.

{runs}"""


def show(t: Trace, tools: Toolbox) -> str:
    lines = [f"task = {json.dumps(t.task)}"]
    for c in t.calls:
        args = ", ".join(f"{k}={v!r}" for k, v in c.args.items())
        back = "" if tools.is_write(c.tool) else f" -> {json.dumps(c.result)}"
        lines.append(f"tools.{c.tool}({args}){back}")
    return "\n".join(lines)


class Proxy:
    def __init__(self, call: Any):
        self._call = call

    def __getattr__(self, tool: str) -> Any:
        return lambda **args: self._call(tool, args)


def _try_code(code: str, job: str, traces: list[dict], asks: int, out: Any) -> None:
    """Runs in its own process, so that code from a model can be stopped when it hangs.

    That is not a sandbox: the code can still reach the files and the network of whoever starts it.
    """
    space: dict[str, Any] = {}
    try:
        exec(code, space)
        run = space["run"]
    except Exception as e:
        out.put({"broken": repr(e)})
        return
    tools = JOBS[job].task(0).tools
    misses = []
    for d in traces:
        t, done = Trace.from_dict(d), []
        look = recorded(t, tools)

        def call(tool: str, args: dict, look: Any = look, done: list = done) -> Any:
            if tools.is_write(tool):
                done.append(Call(tool, args, {}))
                return {"ok": True}
            return look(tool, args)

        try:
            run(t.task, Proxy(call))
            problem = (
                "" if effects(done, tools) == effects(t.calls, tools) else f"it did {[(c.tool, c.args) for c in done]}"
            )
        except Exception as e:
            problem = f"it raised {e!r}"
        if problem:
            misses.append(f"For the run\n{show(t, tools)}\n{problem}.")
    tally = {"right": 0, "wrong": 0, "gave up": 0}
    for i in range(asks):
        case = JOBS[job].task(50_000_000 + i)
        rec = Recorder(case.tools, case.task)
        try:
            run(case.task, Proxy(rec.call))
            tally["right" if effects(rec.trace.calls, case.tools) == effects(case.truth, case.tools) else "wrong"] += 1
        except Exception:
            tally["gave up"] += 1
    out.put({"misses": misses, **tally})


def try_code(code: str, job: str, traces: list[dict], asks: int) -> dict:
    q: Any = mp.Queue()
    p = mp.Process(target=_try_code, args=(code, job, traces, asks, q))
    p.start()
    try:
        return q.get(timeout=30)
    except Exception:
        return {"broken": "it did not finish"}
    finally:
        p.kill()


def one(job: str, rows: list[dict], url: str, asks: int, tries: int) -> dict:
    tools = JOBS[job].task(0).tools
    traces = [Trace.from_dict(r) for r in rows]
    prompt = ASK.format(
        n=len(traces), example=next(iter(tools.tools)), runs="\n\n".join(show(t, tools) for t in traces)
    )
    messages = [{"role": "user", "content": prompt}]
    best, history = None, []
    for _ in range(tries):
        reply = chat(url, messages, [], 0, 0.3, 3500)
        text = reply["choices"][0]["message"].get("content") or ""
        found = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
        code = found.group(1) if found else text
        result = try_code(code, job, rows, asks)
        history.append({"code": code, "tokens": reply["usage"], **result})
        misses = result.get("misses")
        if misses is not None and (best is None or len(misses) < len(best["misses"])):
            best = history[-1]
        if misses == []:
            break
        problem = result.get("broken") or misses[0]
        messages = [messages[0], {"role": "assistant", "content": f"```python\n{code}\n```"},
                    {"role": "user", "content": f"That is not right yet. {problem}\nReply with the corrected code block only."}]  # fmt: skip
    return {"job": job, "runs": len(rows), "tries": len(history), "best": best, "history": history}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--url", default="http://localhost:8081")
    ap.add_argument("--runs", type=int, default=15)
    ap.add_argument("--asks", type=int, default=200)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    done = json.loads(args.out.read_text()) if args.out.exists() else []
    todo = [f for f in sorted(args.folder.glob("*.jsonl")) if f.stem not in {d["job"] for d in done}]

    def work(f: Path) -> dict:
        rows = [json.loads(line) for line in f.read_text().splitlines()][: args.runs]
        return one(f.stem, rows, args.url, args.asks, args.tries)

    with ThreadPoolExecutor(1) as pool:
        for r in pool.map(work, todo):
            done.append(r)
            args.out.write_text(json.dumps(done, indent=1))
            best = {k: v for k, v in (r["best"] or {}).items() if k in ("right", "wrong", "gave up")}
            print(r["job"], r["tries"], best, flush=True)


if __name__ == "__main__":
    main()

"""A small agent: a language model on this machine, a policy in plain words and tools.

Any server that speaks the OpenAI chat format works. The results used llama.cpp:
    llama-server -m model.gguf -c 16384 -np 2 --jinja --port 8081
"""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Any

from distill.trace import Recorder, Trace

from .jobs import Case

SYSTEM = """You are an office assistant. Do the task by calling tools, following the policy exactly.
Look up what you need first. Before you act, write one or two short lines that check each rule of the policy
with the real numbers, then call the tool. Use only values you were given or looked up. Never act twice.
When everything is done, reply with the single word DONE.

Policy:
{policy}"""


def schema(case: Case) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": {"type": "object", "properties": dict(t.params), "required": list(t.params)},
            },
        }
        for t in case.tools.tools.values()
    ]


def chat(
    url: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    seed: int,
    temperature: float,
    room: int = 400,
) -> Any:
    body = {
        "messages": messages, **({"tools": tools} if tools else {}), "temperature": temperature, "seed": seed,
        "max_tokens": room, "cache_prompt": True,
    }  # fmt: skip
    req = urllib.request.Request(
        url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)


def run_agent(
    case: Case, url: str = "http://localhost:8081", seed: int = 0, temperature: float = 0.3, max_turns: int = 12
) -> tuple[Trace, dict[str, Any]]:
    """Does one task and returns what happened, with the time and tokens it took."""
    rec = Recorder(case.tools, case.task, id=f"{case.job.name}-{seed}")
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM.format(policy=case.job.policy(case.rules))},
        {"role": "user", "content": "Task: " + json.dumps(case.task)},
    ]
    tools = schema(case)
    start, tokens_in, tokens_out, turns = time.perf_counter(), 0, 0, 0
    for _ in range(max_turns):
        reply = chat(url, messages, tools, seed, temperature)
        turns += 1
        tokens_in += reply["usage"]["prompt_tokens"]
        tokens_out += reply["usage"]["completion_tokens"]
        m = reply["choices"][0]["message"]
        wanted = m.get("tool_calls") or []
        messages.append(
            {"role": "assistant", "content": m.get("content") or "", **({"tool_calls": wanted} if wanted else {})}
        )
        if not wanted:
            break
        for tc in wanted:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
                if name not in case.tools:
                    result: Any = {"error": f"there is no tool {name}"}
                elif set(args) != set(case.tools[name].params):
                    result = {"error": f"arguments must be {sorted(case.tools[name].params)}"}
                else:
                    result = rec.call(name, args)
            except (ValueError, TypeError) as e:
                result = {"error": str(e)}
            messages.append({"role": "tool", "tool_call_id": tc["id"], "name": name, "content": json.dumps(result)})
    cost = {
        "seconds": round(time.perf_counter() - start, 2),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "turns": turns,
    }
    return rec.trace, cost

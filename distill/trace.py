"""What an agent did: its input, the tools it called and what they returned."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Tool:
    """A function the agent may call.

    `writes` marks tools that change something. Distill may repeat a read whenever it likes, but it never
    makes a write until the whole plan is decided. `free_text` lists arguments, such as a note to a
    colleague, whose exact wording does not matter.
    """

    name: str
    fn: Callable[..., Any] | None = None
    writes: bool = False
    free_text: tuple[str, ...] = ()
    description: str = ""
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class Call:
    tool: str
    args: dict[str, Any]
    result: Any = None

    @property
    def failed(self) -> bool:
        return isinstance(self.result, dict) and "error" in self.result

    def to_dict(self) -> dict[str, Any]:
        return {"tool": self.tool, "args": self.args, "result": self.result}


@dataclass
class Trace:
    task: dict[str, Any]
    calls: list[Call] = field(default_factory=list)
    id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "task": self.task, "calls": [c.to_dict() for c in self.calls]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Trace:
        return cls(data["task"], [Call(**c) for c in data["calls"]], data.get("id", ""))


class Toolbox:
    """The tools of one job."""

    def __init__(self, tools: list[Tool]):
        self.tools = {t.name: t for t in tools}

    def __getitem__(self, name: str) -> Tool:
        return self.tools[name]

    def __contains__(self, name: str) -> bool:
        return name in self.tools

    def is_write(self, name: str) -> bool:
        return self.tools[name].writes

    def call(self, name: str, args: dict[str, Any]) -> Any:
        fn = self.tools[name].fn
        if fn is None:
            raise RuntimeError(f"tool {name} has no function attached")
        return fn(**args)


class Recorder:
    """Wraps a toolbox, passes calls through and keeps a copy of everything.

    With `dry=True` writes are noted but not carried out, so an agent can be asked "what would you do?".
    """

    def __init__(self, tools: Toolbox, task: dict[str, Any], id: str = "", dry: bool = False):
        self.tools, self.dry = tools, dry
        self.trace = Trace(copy.deepcopy(task), [], id)

    def call(self, name: str, args: dict[str, Any]) -> Any:
        if self.dry and self.tools.is_write(name):
            result: Any = {"ok": True}
        else:
            result = self.tools.call(name, args)
        self.trace.calls.append(Call(name, copy.deepcopy(args), copy.deepcopy(result)))
        return result


def effects(calls: list[Call], tools: Toolbox) -> list[str]:
    """The writes of a run in a form that can be compared: order and free text do not count."""
    out = []
    for c in calls:
        if tools.is_write(c.tool) and not c.failed:
            args = {k: canon(v) for k, v in c.args.items() if k not in tools[c.tool].free_text}
            out.append(json.dumps([c.tool, args], sort_keys=True, default=str))
    return sorted(out)


def canon(value: Any) -> Any:
    """Money written as 12, 12.0 or 12.004 is the same money."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int | float):
        return round(float(value), 2)
    if isinstance(value, list):
        return [canon(v) for v in value]
    if isinstance(value, dict):
        return {k: canon(v) for k, v in value.items()}
    return value


def from_chat_log(messages: list[dict[str, Any]], task: dict[str, Any], id: str = "") -> Trace:
    """Reads a chat log in the OpenAI tool-calling format, which most agent frameworks can export."""
    calls: dict[str, Call] = {}
    order: list[Call] = []
    for m in messages:
        for tc in m.get("tool_calls") or []:
            raw = tc["function"]["arguments"]
            call = Call(tc["function"]["name"], json.loads(raw) if isinstance(raw, str) else raw)
            calls[tc["id"]] = call
            order.append(call)
        if m.get("role") == "tool" and m.get("tool_call_id") in calls:
            content = m.get("content")
            try:
                calls[m["tool_call_id"]].result = json.loads(content)
            except (TypeError, ValueError):
                calls[m["tool_call_id"]].result = content
    return Trace(task, order, id)

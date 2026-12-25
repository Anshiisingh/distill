"""The life of a job: learn, work in the agent's shadow, work alone, notice changes, learn again."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from .compiler import Compiled, CompileError, compile_traces
from .program import Plan
from .stats import Alarm, Promotion
from .trace import Call, Recorder, Toolbox, Trace, effects

Agent = Callable[[dict[str, Any], Recorder], None]  # does the task by calling recorder.call(tool, args)
Judge = Callable[[dict[str, Any], list[Call], list[Call]], str]  # "code", "agent" or "neither" is right
Mode = Literal["learning", "shadow", "live"]


@dataclass
class Settings:
    first_runs: int = 12  # runs to watch before writing any code
    retry_every: int = 6  # after a failed or outdated attempt, wait for this many new runs
    doubt: float = 0.05  # hand over when rules with more than this share of the weight disagree
    wrong: float = 0.05  # the code may work alone when it is wrong less often than this
    sure: float = 0.95  # how sure to be of that
    audit: float = 0.1  # share of live tasks that the agent also does, to notice changes
    recheck: int = 20  # after a confirmed mistake the agent does every task until this many checks in a row are clean
    memory: int = 80  # learn from at most this many of the latest runs
    calm: float = 0.01  # chance of a false alarm, ever


@dataclass
class Event:
    kind: str  # agent, code, checked, handed over, compiled, promoted, alarm, cannot compile
    text: str = ""


@dataclass
class Outcome:
    by: str  # "agent" or "code"
    calls: list[Call]
    events: list[Event] = field(default_factory=list)
    plan: Plan | None = None


class Job:
    """Runs tasks, with the agent or with code, and decides which of the two may do the next one."""

    def __init__(
        self,
        name: str,
        tools: Callable[[dict[str, Any]], Toolbox] | Toolbox,
        agent: Agent,
        judge: Judge | None = None,
        settings: Settings | None = None,
        seed: int = 0,
    ):
        self.name, self.agent, self.judge = name, agent, judge
        self.tools_for = tools if callable(tools) else (lambda _: tools)
        self.settings = settings or Settings()
        self.rng = random.Random(seed)
        self.mode: Mode = "learning"
        self.traces: list[Trace] = []
        self.compiled: Compiled | None = None
        self.versions: list[str] = []
        self.promotion = Promotion(self.settings.wrong, 1 - self.settings.sure)
        self.alarm = Alarm(self.settings.wrong, self.settings.calm)
        self.next_try = self.settings.first_runs
        self.worried = 0  # clean checks still needed after a mistake
        self.misses: list[int] = []  # positions of runs the current code got wrong

    @property
    def audit_rate(self) -> float:
        """One confirmed mistake sends the code back into the shadow until it has shown itself again."""
        return 1.0 if self.worried > 0 else self.settings.audit

    # --- one task ---------------------------------------------------------------------------------------

    def run(self, task: dict[str, Any]) -> Outcome:
        tools = self.tools_for(task)
        if self.mode == "live" and self.compiled:
            plan = self._plan(task, tools)
            if plan.doubt <= self.settings.doubt:
                if self.rng.random() < self.audit_rate:
                    return self._audit(task, tools, plan)
                # Nothing has been written so far. From here on only the planned writes are made.
                done = [Call(c.tool, c.args, tools.call(c.tool, c.args)) for c in plan.writes]
                return Outcome("code", done, [Event("code")], plan)
            trace = self._ask(task, tools)
            why = plan.reason(self.settings.doubt)
            out = Outcome("agent", trace.calls, [Event("handed over", why)], plan)
            self._learn_from(trace, out)
            return out
        plan = self._plan(task, tools) if self.compiled else None
        trace = self._ask(task, tools)
        out = Outcome("agent", trace.calls, [Event("agent")], plan)
        if self.mode == "shadow" and plan and plan.doubt <= self.settings.doubt:
            self._check(task, tools, plan, trace, out, self.promotion)
            if self.promotion.won:
                self.mode, self.worried = "live", 0
                self.alarm = Alarm(self.settings.wrong, self.settings.calm)
                out.events.append(Event("promoted", f"{self.promotion.checks} checks, {self.promotion.wrong} wrong"))
        self._learn_from(trace, out)
        return out

    def _plan(self, task: dict[str, Any], tools: Toolbox) -> Plan:
        assert self.compiled
        self.compiled.program.tools = tools
        return self.compiled.program.plan(task)

    def _ask(self, task: dict[str, Any], tools: Toolbox) -> Trace:
        rec = Recorder(tools, task, id=str(len(self.traces)))
        self.agent(task, rec)
        return rec.trace

    # --- comparing ----------------------------------------------------------------------------------------

    def _check(self, task: dict[str, Any], tools: Toolbox, plan: Plan, trace: Trace, out: Outcome, bet: Any) -> None:
        """Compares the plan with what the agent did. When they differ, a person says who was right."""
        same = effects(plan.writes, tools) == effects(trace.calls, tools)
        verdict = "code" if same else self.judge(task, plan.writes, trace.calls) if self.judge else "agent"
        bet.see(verdict != "code")
        text = "same" if same else f"different, {verdict} was right"
        out.events.append(Event("checked", text))
        if not same and verdict == "code":
            # The agent slipped. The corrected run is the one worth learning from.
            reads = [c for c in trace.calls if not tools.is_write(c.tool)]
            trace.calls = reads + [Call(c.tool, c.args, {"ok": True}) for c in plan.writes]
        self.worried = max(0, self.worried - 1) if verdict == "code" else self.settings.recheck
        if verdict != "code":
            self.misses.append(len(self.traces))

    def _audit(self, task: dict[str, Any], tools: Toolbox, plan: Plan) -> Outcome:
        """The agent does this one for real, and the code's plan is checked against it."""
        trace = self._ask(task, tools)
        out = Outcome("agent", trace.calls, [], plan)
        self._check(task, tools, plan, trace, out, self.alarm)
        self._learn_from(trace, out)
        if self.alarm.won:
            out.events.append(Event("alarm", f"{self.alarm.wrong} of {self.alarm.checks} checks were wrong"))
            self._restart(out)
        return out

    # --- learning -----------------------------------------------------------------------------------------

    def _learn_from(self, trace: Trace, out: Outcome) -> None:
        self.traces.append(trace)
        if self.mode == "learning" and len(self.traces) >= self.next_try:
            self._compile(out)
        elif self.mode == "shadow" and self.misses and len(self.traces) >= self.misses[-1] + 2:
            self._compile(out)  # the code was wrong, and that run now helps to correct it
        elif self.mode != "learning" and out.plan and out.plan.doubt > self.settings.doubt:
            self._refine(out)

    def _compile(self, out: Outcome) -> None:
        self.misses = []
        try:
            fresh = compile_traces(
                self.traces[-self.settings.memory :], self.tools_for(self.traces[-1].task), self.name
            )
        except CompileError as e:
            self.mode, self.compiled = "learning", None
            self.next_try = len(self.traces) + self.settings.retry_every
            out.events.append(Event("cannot compile", str(e)))
            return
        self._adopt(fresh, out)
        # New code starts from zero: checks of the old code say nothing about it.
        self.mode = "shadow"
        self.promotion = Promotion(self.settings.wrong, 1 - self.settings.sure)

    def _refine(self, out: Outcome) -> None:
        """The agent has settled a case the code was not sure about, which rules some candidates out.

        The checks so far still count, because the code mostly changes where it used to ask, and it goes on being
        checked. If the new case does not fit at all, the code stays as it is and the run is kept aside as odd.
        """
        assert self.compiled
        try:
            fresh = compile_traces(
                self.traces[-self.settings.memory :], self.tools_for(self.traces[-1].task), self.name
            )
        except CompileError:
            return
        if any(t is self.traces[-1] for t, _ in fresh.odd):
            return
        self._adopt(fresh, out)

    def _adopt(self, fresh: Compiled, out: Outcome) -> None:
        self.compiled = fresh
        source = fresh.program.source()
        if not self.versions or self.versions[-1] != source:
            self.versions.append(source)
            out.events.append(Event("compiled", f"version {len(self.versions)} from {len(fresh.used)} runs"))

    def _restart(self, out: Outcome) -> None:
        """The rules seem to have changed: keep only the runs since the first one that did not fit."""
        since = self.misses[0] if self.misses else len(self.traces)
        self.traces = self.traces[since:]
        self.misses = []
        self.mode, self.compiled = "learning", None
        self.next_try = max(self.settings.first_runs, len(self.traces))

    # --- keeping it -----------------------------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Everything needed to go on later. The code is not kept: it is written again from the same runs."""
        used = {id(t) for t in self.compiled.used} | {id(t) for t, _ in self.compiled.odd} if self.compiled else set()
        return {
            "name": self.name,
            "mode": self.mode,
            "traces": [t.to_dict() for t in self.traces],
            "learned_from": [i for i, t in enumerate(self.traces) if id(t) in used],
            "versions": self.versions,
            "promotion": _bet_state(self.promotion),
            "alarm": _bet_state(self.alarm),
            "next_try": self.next_try,
            "worried": self.worried,
            "misses": self.misses,
        }

    def restore(self, data: dict[str, Any]) -> None:
        self.mode, self.versions = data["mode"], data["versions"]
        self.traces = [Trace.from_dict(t) for t in data["traces"]]
        self.next_try, self.worried, self.misses = data["next_try"], data["worried"], data["misses"]
        for bet, state in ((self.promotion, data["promotion"]), (self.alarm, data["alarm"])):
            for key, value in state.items():
                setattr(bet, key, value)
        self.compiled = None
        if data["learned_from"]:
            runs = [self.traces[i] for i in data["learned_from"]]
            self.compiled = compile_traces(runs, self.tools_for(runs[-1].task), self.name)


def _bet_state(bet: Any) -> dict[str, Any]:
    return {"money": bet.money, "checks": bet.checks, "wrong": bet.wrong, "parts": bet.parts}

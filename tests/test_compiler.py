import random

import pytest

from bench.clerk import clerk
from bench.jobs import JOBS
from distill import CompileError, Recorder, compile_traces
from distill.trace import Call, Tool, Toolbox, Trace, effects

RULED = ["refunds", "invoices", "leave", "expenses", "restock", "new_staff", "rooms", "parcels"]


def runs(name, n, slips=0.0, seed=1, rules=None):
    rng, out = random.Random(seed), []
    for i in range(n):
        case = JOBS[name].task(seed * 1000 + i, rules)
        rec = Recorder(case.tools, case.task, str(i))
        clerk(case, rec, rng, slips)
        out.append(rec.trace)
    return out, case.tools


def score(program, name, n=100):
    right = wrong = asked = 0
    for i in range(n):
        case = JOBS[name].task(900_000 + i)
        program.tools = case.tools
        plan = program.plan(case.task)
        if plan.doubt > 0.05:
            asked += 1
        elif effects(plan.writes, case.tools) == effects(case.truth, case.tools):
            right += 1
        else:
            wrong += 1
    return right, wrong, asked


@pytest.mark.parametrize("name", RULED)
def test_learns_every_job_that_follows_rules(name):
    traces, tools = runs(name, 40)
    done = compile_traces(traces, tools, name)
    right, wrong, _ = score(done.program, name)
    assert wrong <= 3
    assert right >= 60
    assert done.replay()["different"] == 0


@pytest.mark.parametrize("name", RULED)
def test_written_code_does_the_same_as_the_program(name):
    traces, tools = runs(name, 30)
    program = compile_traces(traces, tools, name).program
    space = {}
    exec(program.source(), space)
    for i in range(40):
        case = JOBS[name].task(700_000 + i)
        rec = Recorder(case.tools, case.task)

        class Proxy:
            def __getattr__(self, tool, rec=rec):
                return lambda **args: rec.call(tool, args)

        program.tools = case.tools
        plan = program.plan(case.task)
        if not plan.refused:
            space["run"](case.task, Proxy())
            assert effects(rec.trace.calls, case.tools) == effects(plan.writes, case.tools)


def test_a_job_that_needs_judgement_is_refused():
    traces, tools = runs("complaints", 30)
    with pytest.raises(CompileError, match="priority of set_priority"):
        compile_traces(traces, tools)


@pytest.mark.parametrize("name", ["expenses", "restock", "new_staff"])
def test_runs_with_mistakes_are_set_aside(name):
    traces, tools = runs(name, 30, slips=0.1, seed=3)
    done = compile_traces(traces, tools, name)
    assert done.odd
    assert score(done.program, name)[1] == 0


def test_asks_about_amounts_between_the_seen_limits():
    tools = Toolbox([Tool("approve", writes=True), Tool("escalate", writes=True)])
    seen = [120, 900, 2400, 3100, 4100, 4400, 5900, 6400, 7100, 8000, 8800, 9100]
    traces = [Trace({"id": f"A{i + 10}", "total": t}, [Call("approve" if t <= 5000 else "escalate", {"id": f"A{i + 10}"}, {})])
              for i, t in enumerate(seen)]  # fmt: skip
    program = compile_traces(traces, tools).program
    assert program.plan({"id": "A77", "total": 300}).doubt < 0.05
    assert program.plan({"id": "A77", "total": 9000}).doubt < 0.05
    unsure = program.plan({"id": "A77", "total": 5200})
    assert unsure.doubt > 0.05
    assert "also fits the past runs" in unsure.reason(0.05)


def test_a_label_that_was_never_seen_is_handed_over():
    traces, tools = runs("new_staff", 30)
    program = compile_traces(traces, tools).program
    plan = program.plan({"name": "Asha Rao", "department": "Legal", "start_date": "2026-01-01"})
    assert "Legal" in plan.refused
    assert plan.writes == []


def test_nothing_is_written_while_planning():
    written = []
    tools = Toolbox([Tool("pay", lambda **a: written.append(a), writes=True)])
    traces = [
        Trace({"id": f"P{i}", "sum": i * 7 + 1}, [Call("pay", {"id": f"P{i}", "sum": i * 7 + 1}, {})]) for i in range(5)
    ]
    plan = compile_traces(traces, tools).program.plan({"id": "P9", "sum": 5})
    assert [c.args for c in plan.writes] == [{"id": "P9", "sum": 5}]
    assert written == []


def test_a_list_that_is_mostly_short_is_still_a_loop():
    tools = Toolbox([Tool("list_bills"), Tool("remind", writes=True)])
    rng, traces = random.Random(5), []
    for i in range(30):
        late = [rng.random() < (0.9 if i < 4 else 0.15) for _ in range(3)]
        bills = [{"bill": f"B{i}{k}", "late": x} for k, x in enumerate(late)]
        calls = [Call("list_bills", {}, {"bills": bills})] + [
            Call("remind", {"bill": b["bill"]}, {}) for b in bills if b["late"]
        ]
        traces.append(Trace({"n": i}, calls))
    done = compile_traces(traces, tools)
    assert not done.odd
    assert "for x in" in done.program.source()

import random

from bench.clerk import clerk
from bench.jobs import JOBS
from distill.job import Job, Settings
from distill.trace import effects, from_chat_log


def life(name, n, change_at=None, slips=0.0, seed=1):
    job, now, rng = JOBS[name], {}, random.Random(seed)

    def judge(task, code, person):
        c = now["case"]
        return "code" if effects(code, c.tools) == effects(c.truth, c.tools) else "agent"

    runner = Job(
        name, lambda _: now["case"].tools, lambda t, rec: clerk(now["case"], rec, rng, slips), judge, Settings(), seed
    )
    rows = []
    for i in range(n):
        now["case"] = c = job.task(seed * 10_000 + i, job.changed if change_at is not None and i >= change_at else None)
        mode, out = runner.mode, runner.run(c.task)
        rows.append((mode, out, effects(out.calls, c.tools) == effects(c.truth, c.tools)))
    return runner, rows


def test_code_works_alone_only_after_enough_checks():
    runner, rows = life("expenses", 150)
    first = next(i for i, (_, out, _) in enumerate(rows) if out.by == "code")
    checks = sum(e.kind == "checked" for _, out, _ in rows[:first] for e in out.events)
    assert checks >= 58
    assert all(ok for _, _, ok in rows)
    assert runner.mode == "live"


def test_a_changed_policy_sets_off_the_alarm_and_is_learned_again():
    runner, rows = life("new_staff", 420, change_at=150)
    kinds = [e.kind for _, out, _ in rows[150:] for e in out.events]
    assert "alarm" in kinds
    assert "northwind-group" in runner.versions[-1]
    assert runner.mode == "live"
    assert all(ok for _, _, ok in rows[-100:])


def test_a_job_without_rules_stays_with_the_agent():
    runner, rows = life("complaints", 60)
    assert all(out.by == "agent" for _, out, _ in rows)
    assert runner.mode == "learning"


def test_reads_openai_style_logs():
    log = [
        {
            "role": "assistant",
            "tool_calls": [{"id": "1", "function": {"name": "get_order", "arguments": '{"id": "A1"}'}}],
        },
        {"role": "tool", "tool_call_id": "1", "content": '{"total": 5}'},
        {"role": "assistant", "content": "DONE"},
    ]
    trace = from_chat_log(log, {"id": "A1"})
    assert [(c.tool, c.args, c.result) for c in trace.calls] == [("get_order", {"id": "A1"}, {"total": 5})]

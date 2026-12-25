# Distill

**Turns the repeated work of an AI agent into tested code that knows when it is not sure.** An agent that checks refunds reads the same policy and reasons through it again for every order. Distill watches a few of those runs, works out the rules, and writes them down as plain Python. After that the code does the work, and the agent only gets the cases the code cannot decide.

Writing code from past runs is the easier half. Many different rules fit the same runs, so the code can be wrong without anyone noticing. Distill keeps every rule that still fits, asks the agent when they disagree, tests new code in the agent's shadow, and notices when the policy changes.

![A job over 260 tasks: the code goes live, the policy changes, the alarm rings and the job is learned again](docs/images/life.png)

*One job over 260 tasks. Dark ticks are the agent, orange ticks are the code, and dots are mistakes.*

## What it writes

These lines came from 40 refund runs, two of them with a mistake. Distill never saw the policy, only what was looked up and what was done.

```python
def run(task, tools):
    order = tools.get_order(order_id=task['order_id'])
    if days_between(order['delivered_on'], task['today']) > 30:
        tools.reject_refund(order_id=task['order_id'], reason='too_late')
    elif order['total'] >= 5000:
        tools.ask_manager(order_id=task['order_id'])
    else:
        tools.pay_refund(order_id=task['order_id'], amount=order['total'])
```

The past runs paid 4,028 and escalated 5,317. The code says 5,000, but 4,500 and 5,200 fit too. So an order of 4,800 goes to the agent, with the reason:

> whether to call ask_manager: `order['total'] >= 5000` says no, but `order['total'] >= 4500` also fits the past runs and says yes.

![The limits on a ruler, with the gap where the code may ask, above the written code](docs/images/job.png)

## Results

### A real agent

The agent was gpt-oss-20b, an open model, running on a processor without a graphics card. It did 13 office jobs 15 times each and got 190 of 195 runs right. The code was then tested on 200 new tasks per job.

The same model was also asked to write the code itself from the same 15 runs. It saw where its code did not match them and had up to three tries. The last column acts only when both programs want the same thing.

| Right / wrong / handed over | Distill | Model writes the code | Both agree |
|---|---:|---:|---:|
| Refund requests | 120 / 28 / 52 | 200 / 0 / 0 | 159 / 0 / 41 |
| Supplier invoices | 101 / 50 / 49 | 191 / 9 / 0 | 130 / 9 / 61 |
| Leave requests | 157 / 27 / 16 | 200 / 0 / 0 | 161 / 0 / 39 |
| Expense reports | 200 / 0 / 0 | 200 / 0 / 0 | 200 / 0 / 0 |
| Restocking a warehouse | 200 / 0 / 0 | 33 / 167 / 0 | 33 / 0 / 167 |
| Accounts for new staff | 200 / 0 / 0 | 199 / 1 / 0 | 199 / 0 / 1 |
| Meeting rooms | 184 / 0 / 16 | 184 / 0 / 16 | 184 / 0 / 16 |
| Where is my parcel | 184 / 0 / 16 | 155 / 45 / 0 | 139 / 0 / 61 |
| Sorting complaints by mood | no code | 200 / 0 / 0 | no code |
| Library returns | 179 / 0 / 21 | 200 / 0 / 0 | 186 / 0 / 14 |
| Price quotes | 132 / 0 / 68 | 200 / 0 / 0 | 132 / 0 / 68 |
| Payment reminders | 190 / 0 / 10 | 126 / 74 / 0 | 126 / 0 / 74 |
| Importing contacts | 200 / 0 / 0 | 200 / 0 / 0 | 200 / 0 / 0 |
| **All except complaints** | **2,047 / 105 / 248** | **2,088 / 296 / 16** | **1,849 / 9 / 542** |

- **Neither writer is better everywhere.** The model wrote perfect code for refunds and leave, where Distill made mistakes after only 15 runs. Distill was right on restocking and reminders, where the model's code was wrong in 167 and 74 of 200 tasks.
- **They fail in different places.** Together they were wrong in 9 of 2,400 tasks, but handed over more of them. This was tried after the first two columns were known, and it is not part of the app.
- **15 runs are not enough for Distill alone.** In invoices, refunds and leave it was wrong without noticing. This is why new code must pass about 65 comparisons in the shadow before it acts. This table has no shadow test.
- The model's code for restocking, reminders and parcels also failed on some of the past runs, so checking it against them gives a warning. In three other jobs such a failure was only a mistake of the agent.
- Distill needs no model to write the code and takes seconds. The complaints job has only 12 different messages, so the perfect score there says little.

### A long working life

A real model is too slow here for thousands of tasks, so this test uses a simulated clerk that slips in 5% of them. Twelve jobs ran five times for 600 tasks each, and the policy changed after task 300.

| | Tasks done by code | Wrong |
|---|---:|---:|
| Before the policy change | 10,796 | 8 (0.07%) |
| After the change | 10,379 | 533 (5.1%) |

- Code went live in 57 of 60 lives, usually after 75 to 110 tasks. From then on it did about 88% of the tasks. The rest are random checks and cases it hands over.
- There were no false alarms. When a change affected most tasks, the alarm rang after about 15 to 40 tasks.
- **Small changes are found late or not at all.** When the refund window shrank from 30 to 14 days, most refunds stayed the same, and no alarm rang within 300 tasks.

### Public examples

[Microsoft's PROSE benchmark](https://github.com/microsoft/prose-benchmarks) has text tasks such as "Hone Albert" to "Al". Settings were chosen on every second task, and these are the others.

| Examples shown | Always answers: wrong | Asks when unsure: wrong | Still answers |
|---:|---:|---:|---:|
| 1 | 50.6% | 22.5% | 42% |
| 2 | 19.4% | 12.0% | 48% |
| 3 | 10.5% | 6.9% | 47% |
| 4 | 8.8% | 4.2% | 47% |

Asking removes a third to a half of the mistakes, not all of them. It helps when the real rule is among the ones Distill knows. For the rest there is the shadow test.

### Jobs it was not built with

Four of the jobs were written before the compiler was finished and first compiled after it was frozen (commit `d235580`). Code came out in 7 of 8 tries, answered 1,273 of 1,600 new tasks, and none of the answers was wrong. Two fixes to the compiler came later, so the other tables are not a first try.

## How it works

```mermaid
flowchart LR
  A[Agent does tasks] --> R[Recorded runs]
  R --> C[Find all rules that fit]
  C --> P[Cheapest rule becomes code]
  C --> K[Other rules are kept]
  P --> S[Shadow test<br>agent acts, code is compared]
  S -->|95% sure that under 5% is wrong| L[Code is live]
  K --> Q{Rules agree<br>on this task?}
  L --> Q
  Q -->|yes| D[Code does it]
  Q -->|no| A
  D -. 10% random checks .-> M[Alarm]
  M -->|policy changed| R
```

1. **Finding rules.** Program synthesis, without a language model. Each rule has a price in bits, and the cheapest one becomes the code. Runs that only an expensive rule could explain are set aside as possible mistakes of the agent.
2. **Doubt.** The other rules keep a weight. When rules with more than 5% of it disagree with the code, the task is handed over. A label that was never seen before is always handed over.
3. **No half-finished work.** The code plans every change before it makes the first one. If something is unclear, the agent starts from a clean state.
4. **Shadow test and alarm.** Both are betting tests that can be read after every task without raising false alarms. New code goes live after about 65 clean comparisons.
5. **Relearning.** After an alarm the old runs are dropped, and the page shows both versions of the code side by side.

The reasons behind each part are in [docs/how-it-works.md](docs/how-it-works.md).

## Run it

```bash
docker compose up --build
```

Then open http://localhost:8000. In the demo you hand out tasks, watch the code appear, change the policy and see what happens. A simulated clerk plays the agent, so it needs no model and no key.

Without Docker you need [uv](https://docs.astral.sh/uv/) and Node 22:

```bash
npm --prefix web ci && npm --prefix web run build
uv run uvicorn app.server:create_app --factory
uv run pytest
```

### With your own agent

```python
from distill import Tool, Toolbox
from distill.job import Job

tools = Toolbox([
    Tool("get_order", get_order),
    Tool("pay_refund", pay_refund, writes=True),
])

def agent(task, recorder):
    ...  # your agent calls recorder.call("get_order", {"order_id": ...}) instead of the tools

job = Job("refunds", tools, agent, judge)  # judge says who was right when code and agent differ
job.run({"order_id": "ORD-1234", "today": "2026-08-16"})
```

`distill.trace.from_chat_log` reads logs in the OpenAI tool-calling format.

### Repeat the tests

```bash
git clone https://github.com/microsoft/prose-benchmarks ../prose-benchmarks
mkdir -p results/raw
uv run python -m bench.prose ../prose-benchmarks --part test --out results/raw/prose_test.json
uv run python -m bench.life --out results/raw/life.json
uv run python -m bench.agent_report results/agent_runs --out results/agent.json
uv run python -m bench.collect --runs 15 --out runs     # needs a model server, see bench/agent.py
uv run python -m bench.ask_model runs --out results/model_code.json
uv run python -m bench.both
uv run python -m bench.summary
```

The recorded runs of the agent are in [`results/agent_runs`](results/agent_runs).

## Limits

- It learns what the agent does, not what it should do. A mistake the agent always makes ends up in the code.
- It needs work that follows rules on structured data. Sorting complaints by mood is one of the 13 jobs, and Distill refuses it.
- The rules must be in its vocabulary: copies, sums, limits, dates, small tables, picking from a list, loops with a filter, text pieces. In price quotes the total depends on a discount that the same step works out, and there it often finds no code.
- The jobs were written for this project. They are small, and real company data is messier.
- In the tests a perfect judge settles every disagreement. In real use that is a person's time.

## Related work

Turning agent runs into code is an active field. [TraceCompiler](https://arxiv.org/abs/2608.02680), [typed workflows from traces](https://arxiv.org/abs/2611.36322) and [Skill-DisCo](https://arxiv.org/abs/2606.26669) compile runs with the help of a language model. [AMAR](https://github.com/XKaiiddo/AMAR) and [autocompile](https://github.com/mirkokiefer/autocompile) are open-source tools with the same goal, and AMAR also falls back to the agent and re-checks from time to time. [SkillGuard](https://arxiv.org/abs/2605.10990) watches the services that a skill depends on. Distill puts its effort into the question of when such code can be trusted.

The ideas behind it are older:

- Version spaces: T. Mitchell, *Generalization as search*, 1982.
- Learners that know what they know: L. Li, M. Littman and T. Walsh, *Knows what it knows*, 2008.
- Text rules from examples: S. Gulwani, *Automating string processing in spreadsheets using input-output examples* (FlashFill), 2011.
- Asking about ambiguous programs: V. Le and others, [*Interactive program synthesis*](https://arxiv.org/abs/1703.03539), 2017.
- Tests that can be read at any time: I. Waudby-Smith and A. Ramdas, *Estimating means of bounded random variables by betting*, 2024.

## Licence

MIT. The PROSE examples are Microsoft's, under CC BY-SA 4.0, and are not included here.

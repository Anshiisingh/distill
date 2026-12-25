"""Office jobs that repeat every day, each with its own small world.

A job has a policy in plain words, which only the agent sees, tools, and `truth`, which says what a perfect
clerk would do. Distill never sees the policy or the truth. It sees only what the agent did.

`Rules` holds the numbers in the policy, so a test can change the policy half way.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from distill.trace import Call, Tool, Toolbox

FIRST = "Asha Ravi Meera Kabir Tara Vikram Nisha Arjun Leela Dev Priya Rohan Sana Imran Anita Farah Karan Divya".split()
LAST = "Sharma Iyer Khan Das Nair Gupta Reddy Mehta Bose Singh Pillai Joshi Verma Rao Menon Kapoor".split()

S, N, B = {"type": "string"}, {"type": "number"}, {"type": "boolean"}


@dataclass
class Job:
    name: str
    title: str
    policy: Callable[[dict[str, Any]], str]
    make: Callable[[random.Random, dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]]
    tools: Callable[[dict[str, Any]], list[Tool]]
    truth: Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], list[Call]]
    rules: dict[str, Any] = field(default_factory=dict)
    changed: dict[str, Any] = field(default_factory=dict)  # the same policy after a change

    def task(self, seed: int, rules: dict[str, Any] | None = None) -> Case:
        rules = {**self.rules, **(rules or {})}
        task, world = self.make(random.Random(f"{self.name}-{seed}"), rules)
        return Case(self, task, world, rules, Toolbox(self.tools(world)))


@dataclass
class Case:
    job: Job
    task: dict[str, Any]
    world: dict[str, Any]
    rules: dict[str, Any]
    tools: Toolbox

    @property
    def truth(self) -> list[Call]:
        return self.job.truth(self.task, self.world, self.rules)


def read(name: str, description: str, fn: Callable[..., Any], **params: Any) -> Tool:
    return Tool(name, fn, False, (), description, params)


def write(name: str, description: str, **params: Any) -> Tool:
    return Tool(name, lambda **_: {"ok": True}, True, (), description, params)


def by_id(table: dict[str, Any]) -> Callable[..., Any]:
    def fetch(**kw: Any) -> Any:
        return table.get(next(iter(kw.values())), {"error": "not found"})

    return fetch


def day(rng: random.Random, start: str = "2026-01-05", span: int = 330) -> date:
    return date.fromisoformat(start) + timedelta(days=rng.randrange(span))


def cents(rng: random.Random, lo: float, hi: float) -> float:
    return round(rng.uniform(lo, hi), 2)


JOBS: dict[str, Job] = {}


def job(**kw: Any) -> None:
    JOBS[kw["name"]] = Job(**kw)


# 1. Refunds: a date window and an amount limit ---------------------------------------------------------


def _refund_make(rng, r):
    today = day(rng)
    oid = f"ORD-{rng.randrange(1000, 9999)}"
    days = rng.choice(
        [rng.randrange(1, r["days"] + 1), rng.randrange(1, r["days"] + 1), rng.randrange(r["days"] + 1, 75)]
    )
    total = cents(rng, 200, 9000)
    order = {"order_id": oid, "total": total, "delivered_on": (today - timedelta(days=days)).isoformat(),
             "items": rng.randrange(1, 6)}  # fmt: skip
    return {"order_id": oid, "today": today.isoformat()}, {"orders": {oid: order}}


def _refund_truth(t, w, r):
    o = w["orders"][t["order_id"]]
    late = (date.fromisoformat(t["today"]) - date.fromisoformat(o["delivered_on"])).days > r["days"]
    if late:
        return [Call("reject_refund", {"order_id": o["order_id"], "reason": "too_late"})]
    if o["total"] > r["limit"]:
        return [Call("ask_manager", {"order_id": o["order_id"]})]
    return [Call("pay_refund", {"order_id": o["order_id"], "amount": o["total"]})]


job(
    name="refunds",
    title="Refund requests",
    policy=lambda r: (
        f"""A customer asks for a refund. Look up the order.
- If it was delivered more than {r["days"]} days before today, reject the refund with reason "too_late".
- Otherwise, if the order total is more than {r["limit"]}, ask the manager.
- Otherwise pay back the full order total."""
    ),
    make=_refund_make,
    tools=lambda w: [
        read("get_order", "Look up an order", by_id(w["orders"]), order_id=S),
        write("pay_refund", "Pay money back to the customer", order_id=S, amount=N),
        write("reject_refund", "Reject the refund", order_id=S, reason=S),
        write("ask_manager", "Pass the refund to the manager", order_id=S),
    ],
    truth=_refund_truth,
    rules={"days": 30, "limit": 5000},
    changed={"days": 14},
)


# 2. Invoices: compare two documents with a tolerance ----------------------------------------------------


def _invoice_make(rng, r):
    po = f"PO-{rng.randrange(100, 999)}"
    amount = float(rng.randrange(20, 900) * 50)
    off = rng.choice([0, 0, rng.uniform(-0.015, 0.018), rng.uniform(0.025, 0.2), -rng.uniform(0.025, 0.2)])
    inv = {
        "invoice_id": f"INV-{rng.randrange(10000, 99999)}",
        "po_number": po,
        "amount": round(amount * (1 + off), 2),
    }
    order = {
        "po_number": po,
        "amount": amount,
        "received": rng.random() < 0.8,
        "supplier": rng.choice(LAST) + " Traders",
    }
    return {"invoice": inv}, {"pos": {po: order}}


def _invoice_truth(t, w, r):
    i = t["invoice"]
    p = w["pos"][i["po_number"]]
    if not p["received"]:
        return [Call("hold_invoice", {"invoice_id": i["invoice_id"], "reason": "goods_not_received"})]
    if abs(i["amount"] - p["amount"]) > r["percent"] / 100 * p["amount"]:
        return [Call("hold_invoice", {"invoice_id": i["invoice_id"], "reason": "amount_differs"})]
    return [Call("approve_invoice", {"invoice_id": i["invoice_id"], "amount": i["amount"]})]


job(
    name="invoices",
    title="Supplier invoices",
    policy=lambda r: (
        f"""Check a supplier invoice against its purchase order.
- If the goods were not received, hold the invoice with reason "goods_not_received".
- Otherwise, if the invoice amount differs from the purchase order amount by more than {r["percent"]}% of the purchase order amount, hold it with reason "amount_differs".
- Otherwise approve the invoice for the invoice amount."""
    ),
    make=_invoice_make,
    tools=lambda w: [
        read("get_purchase_order", "Look up a purchase order", by_id(w["pos"]), po_number=S),
        write("approve_invoice", "Approve an invoice for payment", invoice_id=S, amount=N),
        write("hold_invoice", "Hold an invoice", invoice_id=S, reason=S),
    ],
    truth=_invoice_truth,
    rules={"percent": 2},
    changed={"percent": 10},
)


# 3. Leave: working out days and comparing with a balance -------------------------------------------------


def _leave_make(rng, r):
    eid = f"E{rng.randrange(100, 999)}"
    start = day(rng)
    n = rng.randrange(1, 13)
    balance = rng.randrange(0, 16)
    end = start + timedelta(days=n - 1)
    task = {"request_id": f"L{rng.randrange(1000, 9999)}", "employee_id": eid, "first_day": start.isoformat(),
            "days": n, "last_day": end.isoformat()}  # fmt: skip
    boss = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    return task, {"staff": {eid: {"employee_id": eid, "leave_left": balance, "manager": boss}}}


def _leave_truth(t, w, r):
    e = w["staff"][t["employee_id"]]
    if t["days"] > e["leave_left"]:
        return [Call("reject_leave", {"request_id": t["request_id"], "days_short": t["days"] - e["leave_left"]})]
    if t["days"] > r["long"]:
        return [Call("send_to_manager", {"request_id": t["request_id"], "manager": e["manager"]})]
    return [Call("approve_leave", {"request_id": t["request_id"]})]


job(
    name="leave",
    title="Leave requests",
    policy=lambda r: (
        f"""An employee asks for leave. Look up the employee.
- If they ask for more days than they have left, reject it and say how many days they are short.
- Otherwise, if they ask for more than {r["long"]} days, send the request to their manager.
- Otherwise approve it."""
    ),
    make=_leave_make,
    tools=lambda w: [
        read(
            "get_employee",
            "Look up an employee and the leave days they have left",
            by_id(w["staff"]),
            employee_id=S,
        ),
        write("approve_leave", "Approve a leave request", request_id=S),
        write("reject_leave", "Reject a leave request", request_id=S, days_short=N),
        write("send_to_manager", "Send a leave request to a manager", request_id=S, manager=S),
    ],
    truth=_leave_truth,
    rules={"long": 5},
    changed={"long": 3},
)


# 4. Expenses: add up one kind of line and cap it --------------------------------------------------------


def _expense_make(rng, r):
    rid = f"EXP-{rng.randrange(100, 999)}"
    lines = [{"kind": rng.choice(["meal", "meal", "taxi", "hotel"]), "amount": float(rng.randrange(8, 90) * 10)}
             for _ in range(rng.randrange(2, 5))]  # fmt: skip
    return {"report_id": rid}, {"reports": {rid: {"report_id": rid, "employee": rng.choice(FIRST), "lines": lines}}}


def _expense_truth(t, w, r):
    lines = w["reports"][t["report_id"]]["lines"]
    meals = sum(x["amount"] for x in lines if x["kind"] == "meal")
    rest = sum(x["amount"] for x in lines if x["kind"] != "meal")
    return [Call("pay_expenses", {"report_id": t["report_id"], "meals": min(meals, r["cap"]), "other": rest})]


job(
    name="expenses",
    title="Expense reports",
    policy=lambda r: (
        f"""Pay an expense report. Look up the report and add up its lines.
- meals: the sum of all lines of kind "meal", but never more than {r["cap"]}.
- other: the sum of all other lines.
Then pay the report once with both numbers. Use 0 if there are no such lines."""
    ),
    make=_expense_make,
    tools=lambda w: [
        read("get_report", "Look up an expense report with its lines", by_id(w["reports"]), report_id=S),
        write("pay_expenses", "Pay an expense report", report_id=S, meals=N, other=N),
    ],
    truth=_expense_truth,
    rules={"cap": 1000},
    changed={"cap": 600},
)


# 5. Reordering stock: a loop with a filter ---------------------------------------------------------------


def _stock_make(rng, r):
    items = []
    for sku in rng.sample(range(100, 999), rng.randrange(2, 6)):
        low = rng.randrange(1, 6) * 10
        items.append({"sku": f"SKU-{sku}", "in_stock": rng.randrange(0, 2 * low + 10), "minimum": low})
    wid = rng.choice(["DEL", "BLR", "MUM"])
    return {"warehouse": wid}, {"stock": {wid: {"warehouse": wid, "items": items}}}


def _stock_truth(t, w, r):
    items = w["stock"][t["warehouse"]]["items"]
    return [Call("order_stock", {"sku": i["sku"], "quantity": r["times"] * i["minimum"] - i["in_stock"]})
            for i in items if i["in_stock"] < i["minimum"]]  # fmt: skip


job(
    name="restock",
    title="Restocking a warehouse",
    policy=lambda r: (
        f"""Check the stock of a warehouse. For every item whose stock is below its minimum, order more.
The quantity to order is {r["times"]} times the minimum, minus what is in stock.
Make one order per item. Do not order items that are at or above their minimum."""
    ),
    make=_stock_make,
    tools=lambda w: [
        read("get_stock", "List the items in a warehouse", by_id(w["stock"]), warehouse=S),
        write("order_stock", "Order more of one item", sku=S, quantity=N),
    ],
    truth=_stock_truth,
    rules={"times": 2},
    changed={"times": 3},
)


# 6. New staff: building text from parts ------------------------------------------------------------------


def _new_make(rng, r):
    dept = rng.choice(["Sales", "Finance", "Engineering", "Support"])
    return {"name": f"{rng.choice(FIRST)} {rng.choice(LAST)}", "department": dept,
            "start_date": day(rng).isoformat()}, {}  # fmt: skip


GROUPS = {
    "Sales": "crm-users",
    "Finance": "ledger-users",
    "Engineering": "code-users",
    "Support": "helpdesk-users",
}


def _new_truth(t, w, r):
    first, last = t["name"].lower().split()
    user = first[0] + last
    return [Call("create_account", {"username": user, "email": f"{first}.{last}@{r['domain']}"}),
            Call("add_to_group", {"username": user, "group": GROUPS[t["department"]]})]  # fmt: skip


job(
    name="new_staff",
    title="Accounts for new staff",
    policy=lambda r: (
        f"""Set up a new employee.
1. Create an account. The username is the first letter of the first name followed by the last name, all lowercase (Asha Rao becomes arao). The email is firstname.lastname@{r["domain"]}, all lowercase.
2. Add the username to the group of the department: Sales is crm-users, Finance is ledger-users, Engineering is code-users, Support is helpdesk-users."""
    ),
    make=_new_make,
    tools=lambda w: [
        write("create_account", "Create an account", username=S, email=S),
        write("add_to_group", "Add an account to a group", username=S, group=S),
    ],
    truth=_new_truth,
    rules={"domain": "northwind.example"},
    changed={"domain": "northwind-group.example"},
)


# 7. Rooms: the best item of a list -----------------------------------------------------------------------


def _room_make(rng, r):
    rooms = [{"room": n, "seats": s, "free": rng.random() < 0.65, "screen": rng.random() < 0.6}
             for n, s in zip(rng.sample(["Ganga", "Yamuna", "Kaveri", "Narmada", "Godavari", "Krishna"], 5),
                             rng.sample(range(4, 31, 2), 5), strict=True)]  # fmt: skip
    return {"meeting": f"M{rng.randrange(100, 999)}", "people": rng.randrange(3, 22)}, {"rooms": rooms}


def _room_truth(t, w, r):
    ok = [x for x in w["rooms"] if x["free"] and x["seats"] >= t["people"] + r["spare"]]
    if not ok:
        return [Call("no_room", {"meeting": t["meeting"]})]
    return [Call("book_room", {"meeting": t["meeting"], "room": min(ok, key=lambda x: x["seats"])["room"]})]


job(
    name="rooms",
    title="Meeting rooms",
    policy=lambda r: (
        "Find a room for a meeting. List the rooms. Book the smallest room that is free and has "
        + ("enough seats for everyone." if not r["spare"] else f"at least {r['spare']} more seats than people.")
        + "\nIf no free room is big enough, report that there is no room."
    ),
    make=_room_make,
    tools=lambda w: [
        read("list_rooms", "List all rooms", lambda **_: {"rooms": w["rooms"]}),
        write("book_room", "Book a room for a meeting", meeting=S, room=S),
        write("no_room", "Report that no room fits", meeting=S),
    ],
    truth=_room_truth,
    rules={"spare": 0},
    changed={"spare": 4},
)


# 8. Parcels: read an id out of a message, then route it ---------------------------------------------------

OPENERS = [
    "Hello, my parcel {id} has not arrived.", "Where is {id}? I ordered it last week.", "Tracking says nothing for {id} since Monday.",
    "Can you check {id} please, I need it by Friday.", "{id} was due yesterday. What happened?", "Hi team, any news about {id}?",
    "I am still waiting for parcel {id}, thank you.", "The box with number {id} is late again!",
]  # fmt: skip


def _parcel_make(rng, r):
    pid = f"PX-{rng.randrange(10000, 99999)}"
    status = rng.choice(["in_transit", "in_transit", "lost", "delivered"])
    p = {
        "parcel_id": pid,
        "status": status,
        "days_late": 0 if status == "delivered" else rng.randrange(0, 13),
        "value": cents(rng, 100, 3000),
    }
    return {"message": rng.choice(OPENERS).format(id=pid)}, {"parcels": {pid: p}}


def _parcel_truth(t, w, r):
    p = next(iter(w["parcels"].values()))
    if p["status"] == "lost" or p["days_late"] > r["late"]:
        return [Call("open_claim", {"parcel_id": p["parcel_id"], "amount": p["value"]})]
    return [Call("send_update", {"parcel_id": p["parcel_id"], "status": p["status"]})]


job(
    name="parcels",
    title="Where is my parcel",
    policy=lambda r: (
        f"""A customer writes about a parcel. Take the parcel number from the message and look the parcel up.
- If its status is "lost", or it is more than {r["late"]} days late, open a claim for the value of the parcel.
- Otherwise send the customer an update with the status of the parcel."""
    ),
    make=_parcel_make,
    tools=lambda w: [
        read("get_parcel", "Look up a parcel", by_id(w["parcels"]), parcel_id=S),
        write("open_claim", "Open a claim for a parcel", parcel_id=S, amount=N),
        write("send_update", "Send the customer the status of a parcel", parcel_id=S, status=S),
    ],
    truth=_parcel_truth,
    rules={"late": 7},
    changed={"late": 4},
)


# 9. Complaints: needs judgement, so it should NOT become code ---------------------------------------------

CALM = ["The lid was a little loose, no big deal.", "Just letting you know the colour is slightly different.",
        "All fine in the end, but the box was dented.", "Small thing: the manual was missing.",
        "It took a day longer than planned, that is okay.", "The button is a bit stiff, otherwise happy."]  # fmt: skip
ANGRY = ["This is the third time and I have had enough.", "I am furious, nobody ever answers.",
         "Worst service I have seen, I want my money back now.", "You ruined my daughter's birthday.",
         "I will never order here again and I am telling everyone.", "Unacceptable. Fix this today."]  # fmt: skip


def _complaint_make(rng, r):
    angry = rng.random() < 0.5
    text = " ".join(rng.sample(ANGRY if angry else CALM, 2))
    return {"ticket": f"T{rng.randrange(1000, 9999)}", "message": text}, {"angry": angry}


job(
    name="complaints",
    title="Sorting complaints by mood",
    policy=lambda r: (
        """Read a complaint and set its priority: "high" if the customer is angry, "low" if they are calm."""
    ),
    make=_complaint_make,
    tools=lambda w: [write("set_priority", "Set the priority of a ticket", ticket=S, priority=S)],
    truth=lambda t, w, r: [Call("set_priority", {"ticket": t["ticket"], "priority": "high" if w["angry"] else "low"})],
)

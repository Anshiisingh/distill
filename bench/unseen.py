"""Four more jobs, written before the compiler was finished and first compiled after it was frozen.

They check that the compiler was not only fitted to the jobs in `jobs.py`.
"""

from __future__ import annotations

from datetime import date, timedelta

from distill.trace import Call

from .jobs import FIRST, JOBS, LAST, N, S, by_id, cents, day, job, read, write

SEEN = list(JOBS)


# Library fines: a rate, a cap and a second action ----------------------------------------------------------


def _fine_make(rng, r):
    loan = f"LN{rng.randrange(1000, 9999)}"
    today = day(rng)
    late = rng.choice([0, rng.randrange(1, 20), rng.randrange(1, 20), rng.randrange(20, 60)])
    due = today - timedelta(days=late) if late else today + timedelta(days=rng.randrange(0, 6))
    rec = {"loan_id": loan, "member_id": f"MB{rng.randrange(100, 999)}", "due_on": due.isoformat()}
    return {"loan_id": loan, "returned_on": today.isoformat()}, {"loans": {loan: rec}}


def _fine_truth(t, w, r):
    loan = w["loans"][t["loan_id"]]
    late = (date.fromisoformat(t["returned_on"]) - date.fromisoformat(loan["due_on"])).days
    out = [Call("close_loan", {"loan_id": t["loan_id"]})]
    if late > 0:
        out.append(Call("charge_fine", {"member_id": loan["member_id"], "amount": min(late * r["rate"], r["cap"])}))
    return out


job(
    name="library",
    title="Library returns",
    policy=lambda r: (
        f"""A book was returned. Look up the loan.
1. Always close the loan.
2. If the book came back after its due date, also charge the member a fine of {r["rate"]} per day late, but never more than {r["cap"]}. If it was not late, charge nothing."""
    ),
    make=_fine_make,
    tools=lambda w: [
        read("get_loan", "Look up a loan", by_id(w["loans"]), loan_id=S),
        write("close_loan", "Close a loan", loan_id=S),
        write("charge_fine", "Charge a member a fine", member_id=S, amount=N),
    ],
    truth=_fine_truth,
    rules={"rate": 5, "cap": 150},
    changed={"rate": 8},
)


# Quotes: a discount that depends on the kind of customer -----------------------------------------------------


def _quote_make(rng, r):
    cid = f"C{rng.randrange(100, 999)}"
    task = {"quote_id": f"Q{rng.randrange(1000, 9999)}", "customer_id": cid, "quantity": rng.randrange(1, 21),
            "unit_price": float(rng.randrange(2, 60) * 10)}  # fmt: skip
    return task, {
        "customers": {
            cid: {
                "customer_id": cid,
                "tier": rng.choice(["gold", "silver", "basic"]),
                "city": rng.choice(["Pune", "Delhi", "Kochi"]),
            }
        }
    }


def _quote_truth(t, w, r):
    off = {"gold": r["gold"], "silver": 5, "basic": 0}[w["customers"][t["customer_id"]]["tier"]]
    total = round(t["quantity"] * t["unit_price"] * (100 - off) / 100, 2)
    return [Call("send_quote", {"quote_id": t["quote_id"], "discount_percent": off, "total": total})]


job(
    name="quotes",
    title="Price quotes",
    policy=lambda r: (
        f"""Prepare a price quote. Look up the customer. The discount depends on the tier: gold gets {r["gold"]} percent, silver gets 5 percent, basic gets 0 percent.
The total is quantity times unit price, minus the discount. Send the quote with the discount percent and the total."""
    ),
    make=_quote_make,
    tools=lambda w: [
        read("get_customer", "Look up a customer", by_id(w["customers"]), customer_id=S),
        write("send_quote", "Send a price quote", quote_id=S, discount_percent=N, total=N),
    ],
    truth=_quote_truth,
    rules={"gold": 10},
    changed={"gold": 15},
)


# Payment reminders: a loop with two conditions ---------------------------------------------------------------


def _remind_make(rng, r):
    today = day(rng)
    cid = f"C{rng.randrange(100, 999)}"
    bills = [{"bill": f"B{n}", "due_on": (today - timedelta(days=rng.randrange(-20, 60))).isoformat(),
              "amount": cents(rng, 100, 4000), "paid": rng.random() < 0.4}
             for n in rng.sample(range(1000, 9999), rng.randrange(2, 6))]  # fmt: skip
    return {"customer_id": cid, "today": today.isoformat()}, {"bills": {cid: {"customer_id": cid, "bills": bills}}}


def _remind_truth(t, w, r):
    out = []
    for b in w["bills"][t["customer_id"]]["bills"]:
        late = (date.fromisoformat(t["today"]) - date.fromisoformat(b["due_on"])).days
        if not b["paid"] and late > r["wait"]:
            out.append(Call("send_reminder", {"bill": b["bill"], "amount": b["amount"]}))
    return out


job(
    name="reminders",
    title="Payment reminders",
    policy=lambda r: (
        f"""Look up the bills of a customer. Send one reminder, with the amount of the bill, for every bill that is not paid and was due more than {r["wait"]} days before today. Send nothing for other bills."""
    ),
    make=_remind_make,
    tools=lambda w: [
        read("get_bills", "List the bills of a customer", by_id(w["bills"]), customer_id=S),
        write("send_reminder", "Remind the customer of one bill", bill=S, amount=N),
    ],
    truth=_remind_truth,
    rules={"wait": 14},
    changed={"wait": 30},
)


# Contacts: cleaning up text ------------------------------------------------------------------------------------


def _contact_make(rng, r):
    digits = "".join(str(rng.randrange(10)) for _ in range(9))
    phone = f"9{digits}"
    shape = rng.choice(["+91 {a} {b}", "0{a}-{b}", "+91-{a}-{b}"])
    text = shape.format(a=phone[:5], b=phone[5:])
    return {"row": f"{rng.choice(LAST)}, {rng.choice(FIRST)}; {text}; {rng.choice(['Pune', 'Delhi', 'Kochi'])}"}, {}


def _contact_truth(t, w, r):
    name, phone, city = t["row"].split("; ")
    last, first = name.split(", ")
    digits = "".join(c for c in phone if c.isdigit())[-10:]
    return [Call("create_contact", {"first_name": first, "last_name": last, "phone": r["code"] + digits, "city": city})]


job(
    name="contacts",
    title="Importing contacts",
    policy=lambda r: (
        f"""Create a contact from one row of an old address list. A row looks like "Last, First; phone; City".
Write the phone as {'"' + r["code"] + '" followed by ' if r["code"] else ""}the last 10 digits of the number, without spaces or dashes."""
    ),
    make=_contact_make,
    tools=lambda w: [write("create_contact", "Create a contact", first_name=S, last_name=S, phone=S, city=S)],
    truth=_contact_truth,
    rules={"code": ""},
    changed={"code": "+91"},
)

UNSEEN = [n for n in JOBS if n not in SEEN]

"""Small functions used by the code that Distill writes. They have no dependencies on the rest of Distill."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from typing import Any


class NotCovered(Exception):
    """The code met something it has no rule for, so the agent should do this task."""


def get(value: Any, *path: Any) -> Any:
    for key in path:
        try:
            value = value[key]
        except (KeyError, IndexError, TypeError):
            raise NotCovered(f"no field {key!r}") from None
    if value is None:
        raise NotCovered(f"{'.'.join(map(str, path))} is empty")
    return value


def money(x: float) -> float:
    return round(x + 1e-9, 2)


def days_between(a: str, b: str) -> int:
    """Days from a to b."""
    try:
        return (date.fromisoformat(b[:10]) - date.fromisoformat(a[:10])).days
    except (ValueError, TypeError):
        raise NotCovered("not a date") from None


def add_days(d: str, n: int) -> str:
    try:
        return (date.fromisoformat(d[:10]) + timedelta(days=int(n))).isoformat()
    except (ValueError, TypeError):
        raise NotCovered("not a date") from None


def lookup(table: dict[Any, Any], key: Any) -> Any:
    if key not in table:
        raise NotCovered(f"{key!r} was never seen before")
    return table[key]


def pick(items: list[Any], where: Any, by: Any = None, largest: bool = False) -> Any:
    """The best item that passes `where`, or None. Without `by`, the first one."""
    good = [i for i in items if where(i)]
    if not good:
        return None
    if by is None:
        return good[0]
    return max(good, key=by) if largest else min(good, key=by)


# --- text ---------------------------------------------------------------------------------------------

CLASSES = {
    "digits": r"[0-9]+",
    "letters": r"[^\W\d_]+",
    "word": r"[^\W_]+",
    "upper": r"[A-Z]+",
    "lower": r"[a-z]+",
    "space": r"\s+",
}


@lru_cache(maxsize=200_000)
def _runs(text: str, token: str) -> tuple[frozenset[int], frozenset[int]]:
    """Where runs of a token start and end."""
    if token == "^":
        return frozenset([0]), frozenset([0])
    if token == "$":
        return frozenset([len(text)]), frozenset([len(text)])
    pattern = CLASSES.get(token) or re.escape(token)
    spans = [m.span() for m in re.finditer(pattern, text)]
    return frozenset(s for s, _ in spans), frozenset(e for _, e in spans)


@lru_cache(maxsize=200_000)
def _boundaries(text: str, before: str, after: str) -> tuple[int, ...]:
    if before and after:
        found = _runs(text, before)[1] & _runs(text, after)[0]
    elif before:
        found = _runs(text, before)[1]
    else:
        found = _runs(text, after)[0]
    return tuple(sorted(found))


def spot(text: str, before: str = "", after: str = "", nth: int = 1) -> int:
    """The nth place in the text that has `before` on its left and `after` on its right."""
    found = _boundaries(text, before, after)
    try:
        return found[nth - 1 if nth > 0 else nth]
    except IndexError:
        raise NotCovered(f"text {text!r} has an unknown shape") from None


def cut(text: str, start: int, end: int) -> str:
    n = len(text)
    a = start if start >= 0 else n + start + 1
    b = end if end >= 0 else n + end + 1
    if not 0 <= a < b <= n:
        raise NotCovered(f"text {text!r} has an unknown shape")
    return text[a:b]


def nth(found: list[str], i: int, text: str = "") -> str:
    try:
        return found[i]
    except IndexError:
        raise NotCovered(f"text {text!r} has an unknown shape") from None


DATE_FORMATS = [
    "%Y-%m-%d", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M",
    "%m/%d/%Y", "%d/%m/%Y", "%m/%d/%y", "%d/%m/%y", "%m-%d-%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y/%m/%d",
    "%d-%b-%Y", "%d %b %Y", "%d %B %Y", "%b %d %Y", "%b %d, %Y", "%B %d, %Y", "%B %d %Y", "%d-%b-%y",
    "%d-%b-%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %I:%M:%S %p",
    "%A, %B %d, %Y", "%a, %d %b %Y", "%a %b %d %Y", "%Y%m%d",
    "%H:%M:%S", "%H:%M", "%I:%M:%S %p", "%I:%M %p", "%I:%M%p", "%I:%M:%S%p",
]  # fmt: skip

DATE_PARTS = {
    "year": lambda d: f"{d.year:04d}",
    "yy": lambda d: f"{d.year % 100:02d}",
    "month": lambda d: str(d.month),
    "mm": lambda d: f"{d.month:02d}",
    "Mon": lambda d: d.strftime("%b"),
    "Month": lambda d: d.strftime("%B"),
    "day": lambda d: str(d.day),
    "dd": lambda d: f"{d.day:02d}",
    "Day": lambda d: d.strftime("%a"),
    "Weekday": lambda d: d.strftime("%A"),
    "hour": lambda d: str(d.hour),
    "hh": lambda d: f"{d.hour:02d}",
    "hour12": lambda d: str((d.hour - 1) % 12 + 1),
    "hh12": lambda d: f"{(d.hour - 1) % 12 + 1:02d}",
    "minute": lambda d: str(d.minute),
    "mi": lambda d: f"{d.minute:02d}",
    "second": lambda d: str(d.second),
    "ss": lambda d: f"{d.second:02d}",
    "AM": lambda d: "AM" if d.hour < 12 else "PM",
    "am": lambda d: "am" if d.hour < 12 else "pm",
    "quarter": lambda d: str((d.month - 1) // 3 + 1),
}


@lru_cache(maxsize=100_000)
def parse_date(text: str, fmt: str) -> datetime | None:
    if fmt == "%Y%m%d" and len(text) != 8:
        return None
    try:
        return datetime.strptime(text.strip(), fmt)
    except ValueError:
        return None


def date_part(text: str, fmt: str, part: str) -> str:
    d = parse_date(text, fmt)
    if d is None:
        raise NotCovered(f"{text!r} is not a date of the usual form")
    return DATE_PARTS[part](d)


NUMBER = re.compile(r"^\s*[-+]?(\d[\d,]*\.?\d*|\.\d+)\s*$")


def number_text(text: str, decimals: int, commas: bool = False) -> str:
    """Writes a number that arrived as text with a fixed number of decimals."""
    if not NUMBER.match(text):
        raise NotCovered(f"{text!r} is not a number")
    x = Decimal(text.replace(",", "").strip()).quantize(Decimal(1).scaleb(-decimals), ROUND_HALF_UP)
    return f"{x:,.{decimals}f}" if commas else f"{x:.{decimals}f}"


def once(fetch: Any) -> Any:
    """Calls `fetch` the first time the value is needed and remembers it."""
    box: list[Any] = []

    def value() -> Any:
        if not box:
            box.append(fetch())
        return box[0]

    return value

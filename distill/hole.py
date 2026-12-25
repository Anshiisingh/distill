"""A hole holds every cheap rule that fits the past runs, not only the best one.

The idea comes from version spaces (Mitchell, 1982) and "knows what it knows" learning (Li, Littman and Walsh,
2008). If the rule the agent really follows is among the candidates, then an answer that all candidates share
must be right. When they differ, the past runs did not settle this case.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .expr import Env, Expr
from .helpers import NotCovered
from .trace import canon


@dataclass
class Doubt:
    """Why the code is not sure about one value."""

    share: float  # weight of the rules that disagree, 0 to 1
    rule: Expr
    says: Any
    rival: Expr | None = None
    rival_says: Any = None
    text: str = ""


@dataclass
class Hole:
    options: list[tuple[float, Expr]]  # cheapest first; the price is in bits
    label: str = ""
    weights: list[float] = field(default_factory=list)

    def __post_init__(self):
        self.options.sort(key=lambda o: o[0])
        best = self.options[0][0]
        self.weights = [2.0 ** -(c - best) for c, _ in self.options]

    @property
    def best(self) -> Expr:
        return self.options[0][1]

    def decide(self, env: Env) -> tuple[Any, Doubt]:
        """The best rule's answer, and how much weight the rules that say otherwise carry."""
        rule = self.best
        says = rule.ev(env)  # NotCovered goes up to the caller: without a best answer there is no plan
        key = canon(says)
        against, total = 0.0, 0.0
        rival, rival_says = None, None
        for (_, e), w in zip(self.options, self.weights, strict=True):
            total += w
            try:
                other = e.ev(env)
            except NotCovered as why:
                other = why
            if isinstance(other, NotCovered) or canon(other) != key:
                against += w
                if rival is None and not isinstance(other, NotCovered):
                    rival, rival_says = e, other
        return says, Doubt(against / total, rule, says, rival, rival_says)

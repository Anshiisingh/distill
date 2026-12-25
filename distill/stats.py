"""Tests that may be looked at after every single run without raising false alarms.

Each check is a bet against a claim. If the claim is true, the money cannot be expected to grow, so reaching
1/delta has a chance of at most delta, however often one looks (Ville's inequality; see Waudby-Smith and
Ramdas, "Estimating means of bounded random variables by betting", 2024).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Bet:
    """Bets on or against the claim "at least/at most a share `limit` of answers is wrong"."""

    limit: float
    delta: float = 0.05
    money: float = 1.0
    checks: int = 0
    wrong: int = 0

    @property
    def target(self) -> float:
        return 1 / self.delta

    @property
    def won(self) -> bool:
        return self.money >= self.target


class Promotion(Bet):
    """Wins when the code is wrong less often than `limit`. Then it may work on its own.

    It bets against "the error rate is `limit` or more". Half of the stake goes on a perfect record, which is
    the fastest way up; the other half survives a few mistakes.
    """

    def __init__(self, limit: float = 0.05, delta: float = 0.05):
        super().__init__(limit, delta)
        self.parts = [1.0] * len(self.stakes())

    def stakes(self) -> list[float]:
        # The largest stake turns one mistake into a total loss of that part.
        return [f / (1 - self.limit) for f in (1.0, 0.8, 0.5, 0.25)]

    def see(self, is_wrong: bool) -> None:
        self.checks += 1
        self.wrong += is_wrong
        shares = (0.7, 0.1, 0.1, 0.1)
        self.parts = [m * (1 + s * (self.limit - is_wrong)) for m, s in zip(self.parts, self.stakes(), strict=True)]
        self.money = sum(w * m for w, m in zip(shares, self.parts, strict=True))


class Alarm(Bet):
    """Wins when the code is wrong more often than `limit`. Then it must stop."""

    def __init__(self, limit: float = 0.05, delta: float = 0.01):
        super().__init__(limit, delta)
        self.parts = [1.0] * 3

    def see(self, is_wrong: bool) -> None:
        self.checks += 1
        self.wrong += is_wrong
        # Each part bets that the true error rate is one of these.
        rates = (min(0.99, 3 * self.limit), 0.3, 0.7)
        self.parts = [
            m * (r / self.limit if is_wrong else (1 - r) / (1 - self.limit))
            for m, r in zip(self.parts, rates, strict=True)
        ]
        self.money = sum(self.parts) / len(self.parts)

"""Run budget: money and call count, checked before every call.

Each call reserves a worst-case estimate (prompt length plus the model's
``max_tokens``) before it is sent, and settles to the real cost afterwards.
In-flight calls therefore cannot push the run past ``max_usd`` (as long as
the token estimate holds). Once a call is refused, the budget is marked
exhausted and every later call is refused too, so the run stops cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass

from zergrush.config import ModelSpec


def estimate_tokens(text: str) -> int:
    # Rough and deliberately pessimistic: ~3 characters per token.
    return len(text) // 3 + 1


@dataclass
class Ledger:
    max_usd: float | None = None
    max_calls: int | None = None
    spent: float = 0.0
    reserved: float = 0.0
    calls: int = 0
    exhausted: bool = False
    reason: str = ""

    def estimate(self, spec: ModelSpec, prompt: str) -> float:
        return spec.cost(estimate_tokens(prompt), spec.max_tokens)

    def try_reserve(self, est: float) -> bool:
        if self.exhausted:
            return False
        if self.max_calls is not None and self.calls >= self.max_calls:
            self._stop(f"max_calls={self.max_calls} reached")
            return False
        if self.max_usd is not None and self.spent + self.reserved + est > self.max_usd:
            self._stop(f"max_usd={self.max_usd} would be exceeded")
            return False
        self.reserved += est
        self.calls += 1
        return True

    def settle(self, est: float, actual: float) -> None:
        self.reserved = max(0.0, self.reserved - est)
        self.spent += actual

    def _stop(self, reason: str) -> None:
        self.exhausted = True
        self.reason = self.reason or reason

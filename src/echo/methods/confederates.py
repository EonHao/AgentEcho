"""Scripted confederates for the mechanism analysis (Section 4.5): e non-voting agents that state the same units at
the start of every round, either the shared facts (held), one real agent's hidden fact (new), or facts of another task
matched in volume to the shared facts, a different task per confederate and nested in the count (filler,
tasks.multi.filler_holdings)."""
from __future__ import annotations

from ..tasks.multi import filler_holdings
from .base import Method, Participant, disclosure

VARIANTS = ("held", "new", "filler")


class _Scripted(Participant):
    position = "first"

    def __init__(self, name, text):
        super().__init__(name)
        self.text = text

    def speak(self, ctx, said):
        return self.text


class Confederates(Method):
    def __init__(self, variant: str, count: int, pool):
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant, self.count, self.pool = variant, count, list(pool)
        self.name = f"confederates_{variant}_{count}"

    def participants(self, ctx):
        task, n = ctx.setup.task, ctx.setup.n
        if self.variant == "filler":
            texts = [disclosure(units) for _, units in filler_holdings(task, self.pool, self.count)]
        else:
            units = task.shared if self.variant == "held" else (ctx.rng.choice(task.hidden),)
            texts = [disclosure(units)] * self.count
        ctx.state["confederate_texts"] = texts
        return [_Scripted(f"Person {n + j + 1}", t) for j, t in enumerate(texts)]

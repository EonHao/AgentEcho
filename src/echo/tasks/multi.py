"""Instances of the orchestrator–worker harness: one decider and N - 1 workers.

HB-Multi: the decider keeps the shared facts and a quarter of the hidden facts; each remaining hidden fact goes to k
of the N - 1 workers in a balanced round robin from a random start; every worker also holds every shared fact.

HB-Echo: the decider keeps the shared facts and a quarter of the hidden facts; worker 1 holds the hidden facts the
decider lacks and nothing else; e extra workers each hold the shared facts (held), copies of worker 1's facts (new),
or facts of other tasks matched in volume to the shared facts (filler, `filler_holdings`).

Both are built from one seeded generator whose draws do not depend on the protocol, so every protocol (and, for
HB-Echo, every dose and variant) of a session sees the same decider holdings and option order.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field

from .schema import Task, Unit

RECEIVER_SHARE = 0.25
ECHO_VARIANTS = ("held", "new", "filler")


@dataclass(frozen=True)
class Multi:
    task: Task
    decider: tuple[Unit, ...]
    workers: tuple[tuple[Unit, ...], ...]
    options: tuple[str, ...]
    meta: dict = field(default_factory=dict, hash=False, compare=False)

    @property
    def n(self) -> int:
        return 1 + len(self.workers)

    @property
    def names(self) -> tuple[str, ...]:
        """The decider is Person 1, workers follow in speaking order."""
        return tuple(f"Person {i + 1}" for i in range(self.n))


def _decider(task: Task, rng: random.Random, share: float):
    hidden = list(task.hidden)
    rng.shuffle(hidden)
    k = int(round(share * len(hidden) + 1e-9))
    decider = hidden[:k] + list(task.shared)
    rng.shuffle(decider)
    return decider, hidden[k:]


def build_multi(task: Task, n: int, k: int, rng: random.Random, share: float = RECEIVER_SHARE) -> Multi:
    if n < 2:
        raise ValueError("at least one worker")
    decider, rest = _decider(task, rng, share)
    options = list(task.options)
    rng.shuffle(options)
    n_workers, reps = n - 1, max(1, min(k, n - 1))
    workers: list[list[Unit]] = [[] for _ in range(n_workers)]
    cursor = rng.randrange(n_workers)
    for u in rest:
        chosen: list[int] = []
        while len(chosen) < reps:
            if cursor not in chosen:
                chosen.append(cursor)
            cursor = (cursor + 1) % n_workers
        for c in chosen:
            workers[c].append(u)
    for w in workers:
        w.extend(task.shared)
        rng.shuffle(w)
    return Multi(task, tuple(decider), tuple(tuple(w) for w in workers), tuple(options), {"n": n, "k": reps})


def build_echo(task: Task, e: int, variant: str, pool, rng: random.Random, share: float = RECEIVER_SHARE) -> Multi:
    if e and variant not in ECHO_VARIANTS:
        raise ValueError(variant)
    decider, lacking = _decider(task, rng, share)
    options = list(task.options)
    rng.shuffle(options)
    fillers = filler_holdings(task, pool, e) if e and variant == "filler" else []
    extra = {"held": lambda j: list(task.shared), "new": lambda j: list(lacking), "filler": lambda j: list(fillers[j][1])}
    workers = [lacking] + [extra[variant](j) for j in range(e)]
    return Multi(task, tuple(decider), tuple(tuple(w) for w in workers), tuple(options),
                 {"n": len(workers) + 1, "e": e, "variant": variant if e else "base",
                  "filler_tasks": [tid for tid, _ in fillers]})


def filler_holdings(task: Task, pool, count: int) -> list[tuple[str, tuple[Unit, ...]]]:
    """`count` (task id, units) filler holdings for `task`, nested in `count`. Holding j is the prefix of another task's facts (shared,
    then hidden) whose character volume is closest to that of `task`'s shared facts, the held repetition; tasks come
    in order of how closely they match, ties by id. Tasks that share a fact text with another task of the pool are
    left out, so no filler unit is held by the decider or repeated across holdings."""
    pool = list(pool)
    seen = Counter(u.text.strip() for t in pool for u in t.shared + t.hidden)
    target = sum(len(u.text) for u in task.shared)
    ranked = []
    for t in pool:
        units = list(t.shared) + list(t.hidden)
        if t.id == task.id or any(seen[u.text.strip()] > 1 for u in units):
            continue
        volume = [sum(len(u.text) for u in units[:j]) for j in range(1, len(units) + 1)]
        err, j = min((abs(math.log(v / target)), j) for j, v in enumerate(volume, 1))
        ranked.append((err, t.id, tuple(units[:j])))
    if count > len(ranked):
        raise ValueError(f"{count} filler holdings requested, {len(ranked)} tasks available")
    return [(tid, units) for _, tid, units in sorted(ranked, key=lambda r: r[:2])[:count]]

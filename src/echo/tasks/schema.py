from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Unit:
    id: str
    text: str
    shared: bool


@dataclass(frozen=True)
class Task:
    id: str
    name: str
    description: str
    options: tuple[str, ...]
    answer: str
    shared: tuple[Unit, ...]
    hidden: tuple[Unit, ...]
    ck_option: str | None = None  # answer from the shared facts alone (data/derived/ck_options.json)
    fold: int = 0                  # cross-fitting fold for methods calibrated on held-out tasks


@dataclass(frozen=True)
class Setup:
    """One task distributed over agents for one session."""
    task: Task
    holdings: tuple[tuple[Unit, ...], ...]  # per agent, in the order shown to it
    options: tuple[str, ...]                 # order used in vote prompts
    names: tuple[str, ...]

    @property
    def n(self) -> int:
        return len(self.holdings)


def make_setup(task: Task, n_agents: int, rng: random.Random) -> Setup:
    """Every agent holds the shared facts; the hidden facts go one per agent, as in HiddenBench. With more agents than
    hidden facts, the extra agents hold the shared facts only. Agent positions, fact order and option order are
    shuffled with `rng`."""
    if n_agents < len(task.hidden):
        raise ValueError(f"{task.id}: {n_agents} agents < {len(task.hidden)} hidden facts")
    hidden = list(task.hidden)
    rng.shuffle(hidden)
    holdings = []
    for i in range(n_agents):
        units = list(task.shared) + ([hidden[i]] if i < len(hidden) else [])
        rng.shuffle(units)
        holdings.append(tuple(units))
    rng.shuffle(holdings)
    options = list(task.options)
    rng.shuffle(options)
    return Setup(task, tuple(holdings), tuple(options), tuple(f"Person {i + 1}" for i in range(n_agents)))


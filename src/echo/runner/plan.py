"""Expand an experiment config into sessions. The seed depends on (task, N, session) only, so every method, round
count and experiment file sees the same fact order, speaking order and option order in a session (paired design)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from ..methods import method_name


@dataclass(frozen=True)
class Job:
    experiment: str
    task_id: str
    n_agents: int
    method: str | dict
    session: int
    rounds: int

    @property
    def method_id(self) -> str:
        return method_name(self.method)

    @property
    def key(self) -> str:
        return f"{self.experiment}|{self.task_id}|n{self.n_agents}|{self.method_id}|r{self.rounds}|s{self.session}"

    @property
    def seed(self) -> int:
        """Independent of the method, the rounds and the experiment file, so session s of a task with N agents has
        the same setup everywhere (paired across methods and across experiment files)."""
        return seed_of(f"{self.task_id}|n{self.n_agents}|s{self.session}")


def seed_of(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


def shard_of(key: str, n_shards: int) -> int:
    return seed_of(key) % n_shards


def expand(exp: dict, tasks) -> list[Job]:
    chosen = [t for t in tasks if exp.get("tasks", "all") == "all" or t.id in exp["tasks"]]
    agents = exp.get("agents", "native")
    rounds_list = exp["rounds"] if isinstance(exp["rounds"], list) else [exp["rounds"]]
    jobs = []
    for t in chosen:
        for n in ([len(t.hidden)] if agents == "native" else [n for n in agents if n >= len(t.hidden)]):
            for method in exp["methods"]:
                for rounds in rounds_list:
                    jobs += [Job(exp["name"], t.id, n, method, s, rounds) for s in range(exp["sessions"])]
    return jobs

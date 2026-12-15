from __future__ import annotations

import dataclasses
import json
import random
from pathlib import Path

from ..config import ROOT
from .schema import Task, Unit

BENCHMARK = ROOT / "data" / "raw" / "hiddenbench" / "benchmark.json"
CK_OPTIONS = ROOT / "data" / "derived" / "ck_options.json"
FOLDS = 5


def load_tasks(path: Path = BENCHMARK, ck_path: Path = CK_OPTIONS) -> list[Task]:
    raw = json.loads(Path(path).read_text())
    raw = raw if isinstance(raw, list) else list(raw.values())
    ck = json.loads(Path(ck_path).read_text()) if Path(ck_path).exists() else {}
    tasks = []
    for t in raw:
        tid = f"hb{int(t['id']):03d}"
        options = tuple(t["possible_answers"])
        if t["correct_answer"] not in options:
            raise ValueError(f"{tid}: correct answer not among the options")
        tasks.append(Task(
            id=tid, name=t["name"], description=t["description"], options=options, answer=t["correct_answer"],
            shared=tuple(Unit(f"{tid}-s{i}", x, True) for i, x in enumerate(t["shared_information"])),
            hidden=tuple(Unit(f"{tid}-h{i}", x, False) for i, x in enumerate(t["hidden_information"])),
            ck_option=ck.get(tid)))
    return _assign_folds(tasks)


def _assign_folds(tasks: list[Task], k: int = FOLDS) -> list[Task]:
    """Folds stratified by the number of hidden facts: a seeded shuffle within each group, then round robin."""
    folds = {}
    for size in sorted({len(t.hidden) for t in tasks}):
        group = sorted(t.id for t in tasks if len(t.hidden) == size)
        random.Random(f"folds-{size}").shuffle(group)
        folds |= {tid: i % k for i, tid in enumerate(group)}
    return [dataclasses.replace(t, fold=folds[t.id]) for t in tasks]

"""Calibration of the methods that learn from tasks, always on tasks outside the evaluated fold.

AgentPrune: one graph per (model, number of agents, fold), trained on the other folds' tasks. BANDMAS: replay labels
for one full-traffic session per task under its contract; the predictor for a fold is fitted on the other folds'
labels at evaluation time.
Both are deterministic given the model's responses, so an interrupted run replays from the response cache.
"""
from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor

from ..harness.discussion import run_discussion
from ..methods.agentprune import AgentPrune, Graph, artifact_path
from ..methods.bandmas import BandmasContract, labels_path, read_jsonl, replay_labels
from ..tasks import make_setup
from .plan import seed_of
from .store import Store


def train_agentprune(model, tasks, n: int, fold: int, *, rounds: int, iterations: int, batch: int, prune_every: int,
                     prune_rate: float, lr: float, workers: int = 8) -> dict:
    out = artifact_path(model.name, n, fold)
    hyper = {"iterations": iterations, "batch": batch, "prune_every": prune_every, "prune_rate": prune_rate, "lr": lr}
    if out.exists():
        art = json.loads(out.read_text())
        if art["rounds"] != rounds or art["hyperparameters"] != hyper:
            raise ValueError(f"{out} was trained with other settings; move it away to retrain")
        return art
    pool = sorted((t for t in tasks if len(t.hidden) == n and t.fold != fold), key=lambda t: t.id)
    order = random.Random(f"agentprune|n{n}|fold{fold}").sample(pool, len(pool))  # one permutation, cycled
    draws = iter(range(10 ** 9))
    graph, log = Graph(n), []

    def draw():  # the authors' infinite loader over a single permutation
        return order[next(draws) % len(order)]

    def session(it: int, b: int, task):
        key = f"calib-agentprune|{model.name}|n{n}|fold{fold}|it{it}|b{b}"
        method = AgentPrune(graph, sample=True, seed=seed_of(key))
        res = run_discussion(make_setup(task, n, random.Random(seed_of(key))), method, model, rounds=rounds, key=key,
                             seed=seed_of(key))
        return task.id, res["accuracy"], method.grad, res["tokens"]

    with ThreadPoolExecutor(workers) as ex:
        for it in range(iterations):
            outs = list(ex.map(lambda a: session(it, *a), enumerate([draw() for _ in range(batch)])))
            graph.step([(u, g) for _, u, g, _ in outs], lr)
            if (it + 1) % prune_every == 0:
                graph.prune(prune_rate)
            log.append({"iteration": it, "tasks": [t for t, *_ in outs], "utility": [u for _, u, _, _ in outs],
                        "probs": {k: graph.probs(k).round(4).tolist() for k in graph.logits},
                        "active": {k: int(m.sum()) for k, m in graph.masks.items()},
                        "tokens": {k: sum(o[3][k] for o in outs) for k in outs[0][3]}})
    artifact = {"model": model.name, "n": n, "fold": fold, "train_tasks": [t.id for t in pool], "rounds": rounds,
                "hyperparameters": hyper, "graph": graph.to_dict(), "kept_edges": sorted(map(list, graph.kept())),
                "calibration_tokens": {k: sum(x["tokens"][k] for x in log) for k in log[0]["tokens"]}, "log": log}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=1))
    return artifact


def profile_bandmas(model, tasks, *, rounds: int, max_packets: int, workers: int = 8) -> int:
    """Profiles every task without a finished session: a full-traffic session under the BANDMAS contract, then the
    replay labels. The session row is written last, so a task interrupted mid-replay is profiled again (labels are
    keyed, so rewritten labels count once). Returns the number of tasks profiled now."""
    labels, sessions = Store(labels_path(model.name)), Store(labels_path(model.name).with_name("sessions.jsonl"))
    done = {r["task_id"] for r in read_jsonl(sessions.path) if r["rounds"] == rounds}

    def profile(task):
        key = f"calib-bandmas|{model.name}|{task.id}|r{rounds}"
        res = run_discussion(make_setup(task, len(task.hidden), random.Random(seed_of(key))), BandmasContract(),
                             model, rounds=rounds, key=key, seed=seed_of(key))
        usage: dict = {}
        for row in replay_labels(res, model, key=key, max_packets=max_packets, seed=seed_of(key), usage=usage):
            labels.append({"key": f"{task.id}|r{rounds}|{row['message']}.{row['packet']}", "task_id": task.id,
                           "fold": task.fold, "rounds": rounds, **row})
        sessions.append({"key": key, "task_id": task.id, "fold": task.fold, "rounds": rounds, "replay_tokens": usage,
                         **res})

    todo = [t for t in tasks if t.id not in done]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(profile, todo))
    return len(todo)

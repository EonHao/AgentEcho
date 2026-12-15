from __future__ import annotations

import hashlib
import json
import platform
import random
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

from ..config import ROOT, digest, load_yaml, model_config
from ..harness.consilience import run_consilience
from ..harness.discussion import run_discussion
from ..harness.single import run_single
from ..harness.voting import majority
from ..llm import load_model
from ..methods import make_method, method_name
from ..tasks import load_dataset, make_setup
from ..tasks.rewording import load_rewordings, reword
from .plan import Job, expand, shard_of
from .store import Store


def run_job(job: Job, task, model, pool, harness: str = "discussion", rewordings: dict | None = None) -> dict:
    """Runs one session in the experiment's harness: `discussion` (HiddenBench), `single` (reference rows), or
    `orchestrator_worker` (harness/orchestrator_worker.py). With `rewordings`, shared facts are worded differently
    for every agent."""
    setup = make_setup(task, job.n_agents, random.Random(job.seed))
    if rewordings is not None:
        setup = reword(setup, rewordings)
    if harness == "discussion" and job.method_id.startswith("consilience"):  # same budget: N messages per round
        vote = job.method.get("vote", False) if isinstance(job.method, dict) else False
        result = run_consilience(setup, model, max_steps=job.rounds * job.n_agents, key=job.key, vote=vote)
    elif harness == "discussion":
        result = run_discussion(setup, make_method(job.method, pool), model, rounds=job.rounds, key=job.key,
                                seed=job.seed)
    elif harness == "single":
        result = run_reference(job, task, model)
    elif harness == "orchestrator_worker":
        from ..harness import orchestrator_worker
        result = orchestrator_worker.run_job(job, task, model, pool)
    else:
        raise KeyError(f"unknown harness {harness}")
    return {"key": job.key, "experiment": job.experiment, "task_id": job.task_id, "method": job.method_id,
            "method_spec": job.method, "session": job.session, "rounds": job.rounds, "seed": job.seed,
            "model": model.name, "harness": harness, **result}


REFERENCES = ("full_information", "shared_only", "alone")


def run_reference(job: Job, task, model) -> dict:
    """Single-agent reference rows on the session's setup: one agent with all facts, one with the shared facts only,
    or every agent of the setup deciding alone from its own facts."""
    setup = make_setup(task, job.n_agents, random.Random(job.seed))  # the session's option order and holdings
    rng = random.Random(f"reference|{job.seed}")
    if job.method_id == "alone":
        units = list(setup.holdings)
    elif job.method_id == "shared_only":
        units = [rng.sample(task.shared, len(task.shared))]
    elif job.method_id == "full_information":  # shuffled, as HiddenBench's complete-information condition
        units = [rng.sample(task.shared + task.hidden, len(task.shared + task.hidden))]
    else:
        raise KeyError(f"single harness has no method {job.method_id}; use one of {REFERENCES}")
    runs = [run_single(task, u, setup.options, model, key=f"{job.key}|agent{i}") for i, u in enumerate(units)]
    votes = [r["vote"] for r in runs]
    calls = [c for r in runs for c in r["calls"]]
    winner, tied = majority(votes)
    return {"n_agents": job.n_agents, "options": list(setup.options), "answer": task.answer,
            "ck_option": task.ck_option, "votes": votes, "raw_votes": [r["raw_vote"] for r in runs],
            "majority": winner, "majority_tied": tied, "majority_correct": winner == task.answer,
            "accuracy": sum(v == task.answer for v in votes) / len(votes),
            "ck_share": None if task.ck_option is None else sum(v == task.ck_option for v in votes) / len(votes),
            "parse_failures": sum(v is None for v in votes),
            "truncated": sum(c.get("finish_reason") == "length" for c in calls),
            "tokens": {k: sum(c.get(k, 0) for c in calls) for k in ("input_tokens", "output_tokens", "reasoning_tokens")},
            "calls": calls}


def run_experiment(exp_path: str | Path, model_name: str, shard: tuple[int, int] = (0, 1), *, limit: int | None = None,
                   workers: int | None = None, model=None, results_dir: Path = ROOT / "results",
                   methods: list[str] | None = None) -> dict:
    """Runs the sessions of the experiment not yet stored (only those of `methods`, by method name, if given)."""
    exp = load_yaml(exp_path)
    dataset = exp.get("dataset", "hiddenbench")
    if exp.get("tasks") == "hidden_profile":  # the tasks that are hidden profiles for this model (BC-HP)
        from ..tasks.browsecomp import hidden_profile_ids
        exp = {**exp, "tasks": hidden_profile_ids(model_name)}
    tasks = load_dataset(dataset)
    by_id = {t.id: t for t in tasks}
    s, n_shards = shard
    store = Store(results_dir / exp["name"] / model_name / f"shard{s}of{n_shards}.jsonl")
    done = store.done()
    todo = [j for j in expand(exp, tasks) if shard_of(j.key, n_shards) == s and j.key not in done
            and (methods is None or method_name(j.method) in methods)][:limit]
    if methods and (unknown := set(methods) - {method_name(j.method) for j in expand(exp, tasks)}):
        raise ValueError(f"no such methods in {exp['name']}: {sorted(unknown)}")
    cfg = _model_cfg(model_name)
    model = model or load_model(model_name)
    stamp = {"code_hash": code_hash(), "config_hash": digest({"experiment": exp, "model": cfg})}
    _manifest(store.path.with_suffix(".manifests.jsonl"), exp, cfg, shard, len(todo), stamp)
    ok = failed = 0
    with ThreadPoolExecutor(workers or cfg.get("concurrency", 8)) as ex:
        harness, rewordings = exp.get("harness", "discussion"), load_rewordings(dataset) if exp.get("reworded") else None
        futures = {ex.submit(run_job, j, by_id[j.task_id], model, tasks, harness, rewordings): j for j in todo}
        for fut in as_completed(futures):
            try:
                store.append({**fut.result(), **stamp})
                ok += 1
            except Exception:  # the session is not stored and will be rerun
                failed += 1
                print(f"[failed] {futures[fut].key}\n{traceback.format_exc()}", file=sys.stderr, flush=True)
            if (ok + failed) % 50 == 0:
                print(f"[{exp['name']}/{model_name}] {ok + failed}/{len(todo)} ({failed} failed)", flush=True)
    return {"done": ok, "failed": failed, "remaining": len(todo) - ok}


def _model_cfg(name: str) -> dict:
    try:
        return model_config(name)
    except FileNotFoundError:
        return {"name": name}


def code_hash() -> str:
    """Hash of everything that shapes a session: the package source, prompts and model configs."""
    h = hashlib.sha256()
    for f in sorted([*ROOT.glob("src/echo/**/*.py"), *ROOT.glob("prompts/**/*.txt"),
                     *ROOT.glob("configs/models/*.yaml")]):
        h.update(str(f.relative_to(ROOT)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def _manifest(path: Path, exp: dict, model_cfg: dict, shard, n_todo: int, stamp: dict) -> None:
    """One line per run (appended, never overwritten)."""
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True,
                                    text=True).stdout.strip())
    except subprocess.CalledProcessError:
        commit, dirty = None, True
    with path.open("a") as f:
        f.write(json.dumps({
            "experiment": exp, "experiment_hash": digest(exp), "model": model_cfg, "shard": list(shard), **stamp,
            "sessions_to_run": n_todo, "git_commit": commit, "git_dirty": dirty, "started": time.time(),
            "python": platform.python_version(), "packages": {p: version(p) for p in ("openai", "pyyaml", "numpy")},
        }) + "\n")

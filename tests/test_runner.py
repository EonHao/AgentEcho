import json

import yaml
from conftest import scripted_model

from echo.runner import expand, run_experiment, shard_of


def _exp(tmp_path, **kw):
    exp = {"name": "t", "tasks": ["hb001", "hb002"], "agents": "native", "rounds": 2, "sessions": 2,
           "methods": ["default", "reveal_missing"], **kw}
    p = tmp_path / "exp.yaml"
    p.write_text(yaml.safe_dump(exp))
    return p, exp


def test_sessions_are_paired_across_methods(tasks, tmp_path):
    _, exp = _exp(tmp_path)
    jobs = expand(exp, tasks)
    assert len(jobs) == 2 * 2 * 2
    seeds = {}
    for j in jobs:
        seeds.setdefault((j.task_id, j.session), set()).add(j.seed)
    assert all(len(v) == 1 for v in seeds.values()) and len({j.key for j in jobs}) == len(jobs)


def test_shards_partition_the_jobs(tasks, tmp_path):
    _, exp = _exp(tmp_path, sessions=5)
    keys = [j.key for j in expand(exp, tasks)]
    assert sorted(k for s in range(3) for k in keys if shard_of(k, 3) == s) == sorted(keys)


def test_run_stores_and_resumes(tmp_path):
    path, _ = _exp(tmp_path)
    model = scripted_model("none")
    out = run_experiment(path, "mock", (0, 1), model=model, results_dir=tmp_path / "results", workers=2)
    assert out == {"done": 8, "failed": 0, "remaining": 0}
    rows = [json.loads(x) for x in (tmp_path / "results/t/mock/shard0of1.jsonl").read_text().splitlines()]
    assert len(rows) == 8 and {r["method"] for r in rows} == {"default", "reveal_missing"}
    calls = len(model.calls)
    assert run_experiment(path, "mock", (0, 1), model=model, results_dir=tmp_path / "results")["done"] == 0
    assert len(model.calls) == calls
    manifests = [json.loads(x) for x in (tmp_path / "results/t/mock/shard0of1.manifests.jsonl").read_text().splitlines()]
    assert len(manifests) == 2 and manifests[0]["experiment"]["name"] == "t" and manifests[0]["code_hash"]
    assert len({r["code_hash"] for r in rows}) == 1 and rows[0]["config_hash"]


def test_reference_rows(tmp_path, tasks):
    from echo.runner.plan import Job
    from echo.runner.run import run_job
    task = tasks[0]
    model = scripted_model(task.answer)
    alone = run_job(Job("r", task.id, len(task.hidden), "alone", 0, 0), task, model, tasks, "single")
    full = run_job(Job("r", task.id, len(task.hidden), "full_information", 0, 0), task, model, tasks, "single")
    assert len(alone["votes"]) == len(task.hidden) and alone["accuracy"] == 1.0 and len(full["votes"]) == 1
    system = model.calls[-1][0][0]["content"]
    assert all(u.text in system for u in task.shared + task.hidden)


def test_consilience_runs_through_the_runner(tmp_path, setup4):
    from test_consilience import _model
    path, _ = _exp(tmp_path, tasks=[setup4.task.id], methods=["consilience"], sessions=1, rounds=1)
    out = run_experiment(path, "mock", (0, 1), model=_model(setup4, ["route"] * 9, lambda n, s: setup4.options[0]),
                         results_dir=tmp_path / "results", workers=1)
    assert out["done"] == 1
    row = json.loads((tmp_path / "results/t/mock/shard0of1.jsonl").read_text())
    assert row["method_state"]["steps"] == 4 and row["harness"] == "discussion"  # rounds x N steps


def test_run_only_selected_methods(tmp_path):
    import pytest
    import yaml

    from echo.llm import MockModel
    from echo.runner import run_experiment
    exp = {"name": "sel", "tasks": ["hb004"], "agents": "native", "rounds": 1, "sessions": 1,
           "methods": ["default", "share_all"]}
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(exp))
    vote = lambda m, k: '{"vote": "x", "rationale": "r"}' if "JSON format" in m[-1]["content"] else "hi"
    out = run_experiment(path, "mock", model=MockModel(vote), results_dir=tmp_path / "r", methods=["share_all"])
    assert out["done"] == 1
    rows = (tmp_path / "r/sel/mock/shard0of1.jsonl").read_text().splitlines()
    assert [__import__("json").loads(r)["method"] for r in rows] == ["share_all"]
    with pytest.raises(ValueError, match="no such methods"):
        run_experiment(path, "mock", model=MockModel(vote), results_dir=tmp_path / "r", methods=["agentprune"])


def test_keys_rebalance_a_run_and_resume(tmp_path, monkeypatch):
    """scripts/run.py --keys: two processes with disjoint key lists run exactly their sessions into their own shard
    files, a rerun skips what is stored, and the stamped code hash is that of an ordinary run."""
    import importlib.util

    import echo.runner.run as runner
    spec = importlib.util.spec_from_file_location("run_cli", runner.ROOT / "scripts/run.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    path, exp = _exp(tmp_path)
    from echo.tasks import load_dataset
    keys = sorted(j.key for j in expand(exp, load_dataset("hiddenbench")))
    parts = [set(keys[0::2]), set(keys[1::2])]
    for s, part in enumerate(parts):
        monkeypatch.setattr(runner, "expand", expand)
        monkeypatch.setattr(runner, "shard_of", shard_of)
        cli.restrict_to_keys(part, s)
        model = scripted_model("none")
        assert run_experiment(path, "mock", (s, 2), model=model, results_dir=tmp_path / "r")["done"] == len(part)
        assert run_experiment(path, "mock", (s, 2), model=model, results_dir=tmp_path / "r")["done"] == 0
    rows = [json.loads(x) for s in range(2) for x in (tmp_path / f"r/t/mock/shard{s}of2.jsonl").read_text().splitlines()]
    assert sorted(r["key"] for r in rows) == keys
    for s in range(2):
        assert {r["key"] for r in map(json.loads, (tmp_path / f"r/t/mock/shard{s}of2.jsonl").read_text().splitlines())} == parts[s]
    assert {r["code_hash"] for r in rows} == {runner.code_hash()}

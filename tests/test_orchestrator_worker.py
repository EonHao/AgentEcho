import json
import random

import pytest
import yaml

from echo.config import ROOT, load_yaml
from echo.harness import orchestrator_worker as ow
from echo.llm import MockModel
from echo.runner import expand, run_experiment
from echo.tasks.multi import build_echo, build_multi, filler_holdings


def _model(vote=None):
    """Workers write '<name> says hi.'; the decider votes for `vote` or the first option of its vote prompt."""
    def fn(messages, key):
        who = key.split("|")[-1]
        if who == "decider":
            options = messages[-1]["content"].split('"vote": <A string, ')[1].split(">")[0].split(", ")
            return json.dumps({"vote": vote or options[0], "rationale": "r"})
        return f"{who} says hi. " + " ".join(["word"] * 60)
    return MockModel(fn)


def _task(tasks, n_hidden=4):
    return next(t for t in tasks if len(t.hidden) == n_hidden)


@pytest.mark.parametrize("n,k", [(2, 1), (3, 2), (5, 1), (5, 2), (17, 2)])
def test_build_multi(tasks, n, k):
    t = _task(tasks)
    m = build_multi(t, n, k, random.Random(4))
    assert m.n == n and set(t.shared) <= set(m.decider) and sum(not u.shared for u in m.decider) == 1
    assert all(set(t.shared) <= set(w) for w in m.workers)
    for h in t.hidden:
        if h not in m.decider:
            assert sum(h in w for w in m.workers) == min(k, n - 1)
    assert build_multi(t, n, k, random.Random(4)) == m


def test_build_echo_variants_share_the_decider(tasks):
    t, pool = _task(tasks), tasks
    base = build_echo(t, 0, "base", pool, random.Random(9))
    lacking = base.workers[0]
    assert set(lacking) == set(t.hidden) - set(base.decider) and len(base.workers) == 1
    for v in ("held", "new", "filler"):
        m = build_echo(t, 3, v, pool, random.Random(9))
        assert (m.decider, m.options, m.workers[0]) == (base.decider, base.options, lacking) and m.n == 5
    assert all(w == t.shared for w in build_echo(t, 3, "held", pool, random.Random(9)).workers[1:])
    assert all(w == lacking for w in build_echo(t, 3, "new", pool, random.Random(9)).workers[1:])
    filler = build_echo(t, 7, "filler", pool, random.Random(9))
    assert len(set(filler.meta["filler_tasks"])) == 7 and t.id not in filler.meta["filler_tasks"]
    assert build_echo(t, 3, "filler", pool, random.Random(9)).workers == filler.workers[:4]  # nested in e


@pytest.mark.parametrize("tid", ["hb001", "hb002", "hb005", "hb040"])
def test_filler_never_echoes_and_matches_volume(tasks, tid):
    t = next(x for x in tasks if x.id == tid)
    fill = filler_holdings(t, tasks, 15)
    own = {u.text.strip() for u in t.shared + t.hidden}
    texts = [u.text.strip() for _, units in fill for u in units]
    assert not own & set(texts) and len(texts) == len(set(texts))
    assert not {"hb001", "hb002", "hb003"} & {tid for tid, _ in fill}
    target = sum(len(u.text) for u in t.shared)
    ratios = sorted(sum(len(u.text) for u in units) / target for _, units in fill)
    assert tid == "hb005" or 0.8 < ratios[len(ratios) // 2] < 1.25


def test_verbatim_without_back_channel_echoes(tasks):
    t = _task(tasks)
    inst = build_multi(t, 5, 2, random.Random(1))
    res = ow.run_protocol(inst, {"name": "verbatim"}, _model(), key="k", seed=1)
    prompt = res["calls"][-1]["prompt"]
    assert all(f"Person {i + 2}: I have the following information:" in prompt for i in range(4))
    assert all(u.text in prompt for w in inst.workers for u in w)
    assert res["votes"][0] in inst.options and res["parse_failures"] == 0
    assert res["echo"]["share"] > 0.5 and res["bytes"]["reverse"] == 0


@pytest.mark.parametrize("n,k", [(3, 2), (9, 1), (17, 2)])
def test_back_channel_filtering_properties(tasks, n, k):
    """No unit the decider holds is sent, each hidden unit at most once, echo share zero (Corollary 1)."""
    inst = build_multi(_task(tasks), n, k, random.Random(2))
    res = ow.run_protocol(inst, {"name": "verbatim", "backchannel": True}, _model(), key="k", seed=2)
    sent = [u for ids in res["units_sent"] for u in ids]
    assert not set(sent) & {u.id for u in inst.decider} and len(sent) == len(set(sent))
    assert set(sent) == {u.id for w in inst.workers for u in w} - {u.id for u in inst.decider}
    assert res["echo"]["share"] == 0.0
    expected, held = 0, len(inst.decider)
    for ids in res["units_sent"]:
        expected += 8 * held
        held += len(ids)
    assert res["bytes"]["reverse"] == expected


def test_summary_back_channel_writes_from_the_facts_left(tasks):
    """Filtering for summaries: each worker writes from the facts the decider lacks and no earlier worker relayed."""
    inst = build_multi(_task(tasks), 5, 2, random.Random(3))
    model = _model()
    res = ow.run_protocol(inst, {"name": "summary", "backchannel": True}, model, key="k", seed=3)
    keep = res["units_sent"]
    workers = [(m, key.split("|")[-1]) for m, key in model.calls if key.split("|")[-1] != "decider"]
    assert len(workers) == sum(bool(k) for k in keep)
    for msgs, who in workers:
        i = int(who[1:]) - 1
        system, own = msgs[0]["content"], {u.id: u.text for u in inst.workers[i]}
        assert all(own[u] in system for u in keep[i]) and all(u.text not in system for u in inst.decider)
    manifest = sum(len(k) for k in keep[:-1])
    assert res["bytes"]["forward"] == len("\n".join(f"{m['speaker']}: {m['text']}" for m in res["messages"]).encode()) \
        + 8 * manifest
    assert all(len(m["text"].split()) <= 45 for m in res["messages"]) and res["echo"] is None


def test_decider_alone_holds_the_same_facts(tasks):
    inst = build_multi(_task(tasks), 9, 2, random.Random(6))
    res = ow.run_protocol(inst, {"name": "alone"}, _model(), key="k", seed=6)
    assert res["messages"] == [] and "(none)" in res["calls"][-1]["prompt"] and res["bytes"]["forward"] == 0
    assert res["units_sent"] == [[]] * 8 and res["echo"]["sent"] == 0
    assert build_multi(_task(tasks), 2, 1, random.Random(6)).decider == inst.decider


def test_decider_prompt_is_public_before_the_messages(tasks):
    inst = build_multi(_task(tasks), 3, 1, random.Random(0))
    res = ow.run_protocol(inst, {"name": "verbatim"}, _model(), key="k", seed=0)
    prompt = res["calls"][-1]["prompt"]
    before, after = prompt.split("Person 2: ", 1)
    assert all(u.text not in before for u in inst.decider)
    assert all(u.text in after.split("You have received the following information")[1] for u in inst.decider)


def test_random_keep_matches_back_channel_count(tasks):
    inst = build_multi(_task(tasks), 9, 2, random.Random(5))
    bc = ow.run_protocol(inst, {"name": "verbatim", "backchannel": True}, _model(), key="k", seed=5)
    rk = ow.run_protocol(inst, {"name": "verbatim", "random_keep": True}, _model(), key="k", seed=5)
    assert sum(map(len, rk["units_sent"])) == sum(map(len, bc["units_sent"]))
    assert rk["units_sent"] == ow.run_protocol(inst, {"name": "verbatim", "random_keep": True}, _model(), key="k",
                                               seed=5)["units_sent"]
    assert rk["bytes"]["reverse"] == 0


def test_kv_protocol_needs_an_in_process_model(tasks):
    inst = build_multi(_task(tasks), 3, 1, random.Random(0))
    with pytest.raises(ValueError, match="in-process"):
        ow.run_protocol(inst, {"name": "kv_int4"}, _model(), key="k", seed=0)


def test_configs_expand_to_unique_sessions(tasks):
    for f in ("orchestrator_worker", "orchestrator_worker_kv", "relay_dose", "relay_dose_kv"):
        exp = load_yaml(ROOT / "configs" / "experiments" / f"{f}.yaml")
        jobs = expand(exp, tasks)
        assert exp["harness"] == "orchestrator_worker" and len({j.key for j in jobs}) == len(jobs)


def test_runner_end_to_end_and_pairing(tmp_path):
    exp = {"name": "ow", "harness": "orchestrator_worker", "tasks": ["hb001", "hb002"], "agents": "native",
           "rounds": 1, "sessions": 1,
           "methods": [{"name": "verbatim", "n": 5, "k": 2}, {"name": "verbatim", "n": 5, "k": 2, "backchannel": True},
                       {"name": "verbatim", "e": 3, "variant": "held"}, {"name": "verbatim", "e": 0}]}
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(exp))
    out = run_experiment(path, "mock", (0, 1), model=_model(), results_dir=tmp_path / "r", workers=2)
    assert out == {"done": 8, "failed": 0, "remaining": 0}
    rows = [json.loads(x) for x in (tmp_path / "r/ow/mock/shard0of1.jsonl").read_text().splitlines()]
    by = {(r["task_id"], r["method"]): r for r in rows}
    for t in ("hb001", "hb002"):
        a, b = by[(t, "verbatim_k2_n5")], by[(t, "verbatim_backchannel_k2_n5")]
        assert a["decider_units"] == b["decider_units"] and a["options"] == b["options"]
        assert by[(t, "verbatim_e3_variantheld")]["decider_units"] == by[(t, "verbatim_e0")]["decider_units"]
        assert a["n_agents"] == 5 and by[(t, "verbatim_e3_variantheld")]["n_agents"] == 5 and a["harness"] == "orchestrator_worker"


def test_kv_protocols_on_a_tiny_model(tasks, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from tiny_models import tiny_gemma

    from echo.latent import HFModel
    model = HFModel(tiny_gemma(), "tiny", max_tokens=4)
    inst = build_multi(_task(tasks), 3, 1, random.Random(0))
    full = ow.run_protocol(inst, {"name": "kv_full"}, model, key="k", seed=0)
    bc = ow.run_protocol(inst, {"name": "kv_int4", "backchannel": True}, model, key="k", seed=0)
    assert full["bytes"]["forward"] > bc["bytes"]["forward"] > 0 and bc["echo"]["share"] == 0.0
    assert bc["bytes"]["forward"] == bc["relay"]["bytes"] + 8 * len(bc["units_sent"][0])  # relay + manifest
    assert full["calls"][-1]["tag"] == "decider" and len(full["votes"]) == 1
    monkeypatch.setattr(ow, "KVCOMM_DIR", tmp_path)
    small = [t for t in tasks if t.fold != 0][:3]
    monkeypatch.setattr("echo.latent.kvcomm.CALIBRATION_ITEMS", 2)
    comm = ow.run_protocol(inst, {"name": "kvcomm", "ratio": 0.3}, model, key="k", seed=0, pool=small + [inst.task])
    saved, = [json.loads(f.read_text()) for f in (tmp_path / "tiny").glob(f"fold{inst.task.fold}_*.json")]
    assert len(saved["ranking"]) == model.lm.n_layers and comm["relay"]["layers"] == sorted(saved["ranking"][:2])
    lat = ow.run_protocol(inst, {"name": "latentmas", "m": 2}, model, key="k", seed=0)
    chats = [ow.worker_chat(inst, w) for w in inst.workers]
    lens = [len(model.enc(model.render(c))) - (i > 0) for i, c in enumerate(chats)]
    assert lat["relay"]["slots"] == sum(lens) + 2 * len(chats) and lat["relay"]["workers"] == 2
    assert lat["relay"]["chain_bytes"] > lat["bytes"]["forward"] > 0 and len(lat["votes"]) == 1

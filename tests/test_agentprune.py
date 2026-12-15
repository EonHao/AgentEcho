import json

import numpy as np
from conftest import scripted_model

from echo.harness import run_discussion
from echo.methods import agentprune as ap
from echo.methods import make_method
from echo.runner import train_agentprune


def test_candidate_edges_follow_the_speaking_order():
    e = ap.candidate_edges(4)
    assert len(e["spatial"]) == len(e["temporal"]) == 6
    assert all(j < i for j, i in e["spatial"]) and all(j > i for j, i in e["temporal"])


def test_unpruned_graph_is_the_default_discussion(setup4):
    a = run_discussion(setup4, make_method("default"), scripted_model(setup4.options[0]), rounds=3, key="k", seed=1)
    b = run_discussion(setup4, ap.AgentPrune(ap.Graph(4)), scripted_model(setup4.options[0]), rounds=3, key="k", seed=1)
    assert a["calls"] == b["calls"]


def test_pruned_edges_hide_messages_but_not_from_the_vote(setup4):
    g = ap.Graph(4)
    g.masks["spatial"][g.edges["spatial"].index((0, 2))] = False
    g.masks["temporal"][g.edges["temporal"].index((3, 1))] = False
    res = run_discussion(setup4, ap.AgentPrune(g), scripted_model(setup4.options[0]), rounds=2, key="k", seed=1)
    n = setup4.names
    r0 = res["calls"][n[2]][1]["prompt"]
    assert f"{n[0]}:" not in r0 and f"{n[1]}: {n[1]}@r0" in r0
    r1 = res["calls"][n[1]][2]["prompt"]
    assert f"{n[3]}:" not in r1 and f"{n[2]}: {n[2]}@r0" in r1 and f"{n[0]}: {n[0]}@r1" in r1
    assert all(f"{x}: {x}@r1" in res["calls"][n[1]][-1]["prompt"] for x in n)


def test_prune_follows_update_masks():
    g = ap.Graph(4)
    g.logits["spatial"] = np.array([0.5, -1.0, 2.0, -3.0, 1.0, 0.0])
    g.prune(0.25)  # round(6 * 0.25) = 2 lowest
    assert g.masks["spatial"].tolist() == [True, False, True, False, True, True]
    g.prune(0.25)  # round(4 * 0.25) = 1
    assert g.masks["spatial"].tolist() == [True, False, True, False, True, False]
    g.prune(0.01)  # rounds to 0: nothing pruned (the code's floor of one is not applied)
    assert g.masks["spatial"].sum() == 3


def test_reinforce_step_and_sampling():
    g = ap.Graph(3)
    g.step([(1.0, {"spatial": np.array([0.5, -0.5, 0.5]), "temporal": np.zeros(3)})])
    assert np.allclose(g.logits["spatial"], [0.1, -0.1, 0.1], atol=1e-6) and np.allclose(g.logits["temporal"], 0)
    present, grad = ap.Graph(3).sample(3, np.random.default_rng(0))
    assert all(j < i for j, i in present[0])  # no temporal edges in round 1
    assert set(grad["spatial"].tolist()) <= {-1.5, -0.5, 0.5, 1.5}  # x - 0.5 summed over 3 rounds
    assert set(grad["temporal"].tolist()) <= {-1.0, 0.0, 1.0}       # over rounds 2 and 3 only


def test_training_and_evaluation(tasks, tmp_path, monkeypatch):
    monkeypatch.setattr(ap, "ARTIFACTS", tmp_path)
    model = scripted_model("none")
    art = train_agentprune(model, tasks, 3, 0, rounds=2, iterations=2, batch=2, prune_every=1, prune_rate=0.25,
                           lr=0.1, workers=2)
    assert [sum(x["active"].values()) for x in art["log"]] == [4, 4]  # 3 -> 2 per kind, then round(0.5) = 0
    assert art["calibration_tokens"]["input_tokens"] > 0
    assert all(t.fold != 0 and len(t.hidden) == 3 for t in tasks if t.id in art["train_tasks"])
    assert json.loads((tmp_path / "mock" / "n3_fold0.json").read_text())["kept_edges"] == art["kept_edges"]
    task = next(t for t in tasks if len(t.hidden) == 3 and t.fold == 0)
    import random

    from echo.tasks import make_setup
    res = run_discussion(make_setup(task, 3, random.Random(0)), make_method("agentprune"), model, rounds=2, key="e",
                         seed=0)
    assert res["method_state"]["edges"] == [art["kept_edges"]] * 2

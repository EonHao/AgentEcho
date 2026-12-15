import json
import random

from echo.harness import run_discussion
from echo.llm import MockModel
from echo.methods import bandmas as bd
from echo.methods import make_method
from echo.methods.bandmas import (
    Bandmas,
    BandmasContract,
    ShrunkMean,
    admit,
    features,
    frame_bytes,
    packet_type,
    packetize,
    replay_history,
    replay_labels,
)
from echo.runner import profile_bandmas
from echo.tasks import make_setup


def test_packetize():
    assert packetize("East Town is safe. The bridge is flooded! Ok.") == ["East Town is safe.", "The bridge is flooded! Ok."]
    assert packetize("Claim: go east now. Evidence: the bridge is out.") == ["Claim: go east now.",
                                                                              "Evidence: the bridge is out."]
    assert packetize("  one   unfinished  sentence ") == ["one unfinished sentence"]
    assert packetize("**Claim:** go east now.\n**Evidence:** the bridge is out.") == ["Claim: go east now.",
                                                                                 "Evidence: the bridge is out."]


def test_packet_types_follow_the_code():
    assert packet_type("Evidence: the bridge is out.") == "evidence"
    assert packet_type("Hypothesis: maybe east.") == "claim"
    assert packet_type("Please verify the driveway.") == "request"
    assert packet_type("Is the tunnel open?") == "claim"
    assert packet_type("Because the bridge is wrong, go east?") == "correction"


def test_features_buckets():
    f = features("Maybe the bridge is out?", 2, 4)
    assert (f["type"], f["unc"], f["route"], f["turn"], f["size"]) == ("uncertainty", True, "2->all", 3, 0)
    assert [features("x", 0, r)["turn"] for r in range(5)] == [0, 0, 1, 2, 3]
    assert features("y" * 64, 0, 0)["size"] == 0 and features("y" * 65, 0, 0)["size"] == 1


def test_predictor_hierarchy_by_hand():
    text = "The bridge is out."
    rows = [(features(text, 0, 0), 1.0)] * 6 + [(features(text, 1, 0), 0.0)] * 6
    # type 0.5; route 0: (6 + 3) / 12 = 0.75; type x route: (6 + 6 * 0.625) / 12 = 0.8125; markers 0.5;
    # full cell: (6 + 6 * 0.65625) / 12
    assert abs(ShrunkMean(rows).predict(features(text, 0, 0)) - 0.828125) < 1e-12
    assert ShrunkMean([]).predict(features(text, 3, 1)) == 0.0


def test_admit_ranks_by_score_then_id():
    assert admit(["c", "a", "b"], [4, 2, 6], [0.1, 0.9, 0.5], 8) == [1, 2]
    assert admit(["c", "a", "b"], [4, 2, 6], [0.1, 0.9, 0.5], 1) == []
    assert admit(["b", "a"], [5, 5], [0.3, 0.3], 5) == [1]  # tie: the smaller packet id
    assert frame_bytes("hb001", 0, 0, 0, "Claim: go.") > len("Claim: go.")


def _contract_speaker(vote_fn, key_fact="the key fact"):
    def fn(messages, key):
        name = key.split("|")[-2] if "|replay|" not in key else key.split("|")[-1].split("|")[0]
        if "JSON format" in messages[-1]["content"]:
            return json.dumps({"vote": vote_fn(messages), "rationale": "r"})
        name = key.split("|")[-2]
        if name == "Person 1":
            return (f"Claim: go to the answer now. Evidence: {key_fact} is decisive here. Uncertainty: whether the "
                    "tunnel is open. Request: tell me your facts please.")
        return ("Claim: nothing useful from me. Evidence: no relevant facts held. Uncertainty: whether the bridge "
                "holds. Request: share what you know.")
    return MockModel(fn)


class _Fixed:
    def predict(self, f):
        return 1.0 if f["type"] == "evidence" else 0.0


def test_contract_replaces_the_length_instruction(setup4):
    model = _contract_speaker(lambda m: setup4.options[0])
    res = run_discussion(setup4, BandmasContract(), model, rounds=1, key="k", seed=1)
    system = res["systems"]["Person 1"]
    assert "one or two sentences" not in system and "Claim:" not in system  # votes see no contract
    turns = [c for c in res["calls"]["Person 1"] if c["tag"].startswith("r")]
    votes = [c for c in res["calls"]["Person 1"] if "vote" in c]
    assert all(c["prompt"].endswith("or none") and "Claim:" in c["prompt"] for c in turns)
    assert all("Write every message in exactly this format" not in c["prompt"] for c in votes)
    assert len(packetize(res["messages"][0]["text"])) == 4


def test_running_cap_carries_unspent_bytes(setup4):
    res = run_discussion(setup4, Bandmas(_Fixed()), _contract_speaker(lambda m: setup4.options[0]), rounds=2,
                         key="k", seed=1)
    st = res["method_state"]["bandmas"]
    assert st["sent_bytes"] <= max(1, int(0.5 * st["full_bytes"]))
    first = st["messages"][0]
    assert first["types"] == ["claim", "evidence", "uncertainty", "request"] and 1 in first["kept"]
    assert packetize("Claim: go east now. Uncertainty: none. Request: none.") == [
        "Claim: go east now. Uncertainty: none. Request: none."]  # short fields join the previous packet
    assert all("Evidence:" in m["text"] for m in res["messages"])  # the evidence packet is the one admitted


def test_replay_rerenders_exactly(setup4):
    model = _contract_speaker(lambda m: setup4.options[0])
    res = run_discussion(setup4, BandmasContract(), model, rounds=2, key="k", seed=1)
    voter = "Person 3"
    final = next(msgs for msgs, key in model.calls if key.endswith(f"|{voter}|vote2"))
    assert replay_history(res, voter, lambda i, k: True) == final
    first_msg = next(i for i, m in enumerate(res["messages"]) if m["speaker"] == "Person 1")
    cut = replay_history(res, voter, lambda i, k: not (i == first_msg and k == 1))
    assert "the key fact" not in cut[1]["content"] and "Claim: go to the answer now." in cut[1]["content"]
    none = replay_history(res, voter, lambda i, k: False)
    assert "You are the first to speak.\n\nWrite every message" in none[1]["content"] and "(none)" in none[3]["content"]


def test_replay_labels_measure_causal_value(setup4):
    answer, wrong = setup4.task.answer, next(o for o in setup4.options if o != setup4.task.answer)
    model = _contract_speaker(lambda msgs: answer if any("the key fact" in m["content"] for m in msgs) else wrong)
    res = run_discussion(setup4, BandmasContract(), model, rounds=1, key="k", seed=1)
    rows = replay_labels(res, model, key="k", max_packets=100, seed=0)
    values = {(r["message"], r["packet"]): r["value"] for r in rows}
    key_msg = next(i for i, m in enumerate(res["messages"]) if m["speaker"] == "Person 1")
    assert values[(key_msg, 1)] == 0.75  # (1 - 0.25 + 1 - 0.25) / 2: only Person 1 holds it as its own
    assert all(v == 0.0 for k, v in values.items() if k != (key_msg, 1))


def test_profile_resume_and_fold_predictors(tasks, tmp_path, monkeypatch):
    monkeypatch.setattr(bd, "LABELS_DIR", tmp_path)
    small = [t for t in tasks if len(t.hidden) == 3][:4]
    model = _contract_speaker(lambda m: "none")
    assert profile_bandmas(model, small, rounds=1, max_packets=2, workers=2) == 4
    assert profile_bandmas(model, small, rounds=1, max_packets=2, workers=2) == 0
    rows = bd.read_jsonl(tmp_path / "mock" / "labels.jsonl")
    assert len(rows) == 8 and all(r["rounds"] == 1 for r in rows)
    fold = small[0].fold
    assert bd.load_predictor("mock", fold, 1).stats[("type", "claim")][0] + \
        bd.load_predictor("mock", fold, 1).stats[("type", "evidence")][0] + \
        sum(bd.load_predictor("mock", fold, 1).stats[("type", t)][0] for t in ("uncertainty", "request")) == \
        sum(r["fold"] != fold for r in rows)
    res = run_discussion(make_setup(small[0], 3, random.Random(0)), make_method("bandmas"), model, rounds=1, key="e",
                         seed=0)
    assert res["method_state"]["bandmas"]["messages"]
    assert bd.label_diagnostics("mock", 1)["labels"] == 8


def test_replay_keeps_only_the_last_sample_of_a_resampled_turn(setup4):
    base = _contract_speaker(lambda m: setup4.options[0])
    def fn(messages, key):
        if key.endswith("Person 2|r1"):
            return None  # truncated without text: resampled
        return base.fn(messages, key)
    model = MockModel(fn)
    res = run_discussion(setup4, BandmasContract(), model, rounds=2, key="k", seed=1)
    assert res["turn_retries"] == 1
    final = next(msgs for msgs, key in model.calls if key.endswith("|Person 2|vote2"))
    assert replay_history(res, "Person 2", lambda i, k: True) == final

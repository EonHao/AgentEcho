import json

from echo.harness.consilience import INSTRUCTIONS, run_consilience
from echo.llm import MockModel


def _model(setup, actions, belief_of):
    """`actions`: controller choices by step; `belief_of(name, step)`: the option an agent believes in."""
    o = list(setup.options)

    def fn(messages, key):
        parts = key.split("|")
        at = max(i for i, x in enumerate(parts) if x in ("belief", "controller", "score", "speak"))
        parts = parts[at - 2:]  # [session part, "s<step>", kind, (name)]
        step = int(parts[1][1:])
        if parts[2] == "belief":
            best = belief_of(parts[3], step)
            return json.dumps({"belief": {x: (0.9 if x == best else 0.1 / (len(o) - 1)) for x in o},
                               "best_answer": best, "confidence": 0.8, "one_sentence_evidence": "e",
                               "needs_more_information": False})
        if parts[2] == "controller":
            return json.dumps({"action": actions[step] if step < len(actions) else "route", "reason": "r",
                               "expected_effect": "x"})
        if parts[2] == "score":
            return json.dumps({"new_evidence_score": 0.5, "redundancy_score": 0.2})
        return f"message from {parts[3]} at step {step}"
    return MockModel(fn)


def test_routing_instructions_and_votes(setup4):
    o = list(setup4.options)
    names = setup4.names
    belief_of = lambda name, step: o[1] if name == names[2] else o[0]  # Person 3 dissents
    res = run_consilience(setup4, _model(setup4, ["seek_new_evidence", "route", "clarify_disagreement", "challenge"],
                                         belief_of), max_steps=4, key="k")
    traj = res["method_state"]["trajectory"]
    assert [t.get("speaker") for t in traj[:4]] == [names[0], names[1], names[2], names[2]]
    assert traj[3]["instruction"] == INSTRUCTIONS["challenge"].format(lead=o[0])
    assert res["method_state"]["steps"] == 4 and len(res["messages"]) == 4 and "action" not in traj[4]
    assert res["votes"] == [o[0], o[0], o[1], o[0]] and res["majority"] == o[0]
    speak = next(c for c in res["calls"]["consilience"] if c["tag"] == "s1|speak|Person 2")
    assert "Person 1: message from Person 1 at step 0" in speak["prompt"]
    assert "Controller instruction:\n" + INSTRUCTIONS["route"] in speak["prompt"]
    assert speak["prompt"].startswith("You are Person 2, one participant")
    assert "Information visible only to you:" in speak["prompt"]


def test_vote_ends_the_discussion(setup4):
    res = run_consilience(setup4, _model(setup4, ["route", "vote"], lambda n, s: setup4.task.answer), max_steps=10,
                          key="k", vote=True)
    assert res["method_state"]["steps"] == 1 and res["accuracy"] == 1.0
    calls = res["calls"]["consilience"]
    assert sum(c["tag"].endswith("controller") for c in calls) == 2 and sum("|belief|" in c["tag"] for c in calls) == 8


def test_state_and_premature_consensus(setup4):
    res = run_consilience(setup4, _model(setup4, ["route"], lambda n, s: setup4.options[0]), max_steps=1, key="k")
    first, second = res["method_state"]["trajectory"]
    assert first["state"]["D"] == 0.0 and first["state"]["P"] == 0.9   # consensus at 0.9, no evidence yet
    assert second["state"]["G"] == 0.5 and second["state"]["P"] == 0.0  # G = 0.5 lifts the indicator


def test_without_vote_the_controller_is_not_offered_vote(setup4):
    res = run_consilience(setup4, _model(setup4, ["vote", "Seek new evidence", "Clarify"], lambda n, s: setup4.options[0]),
                          max_steps=3, key="k")
    ctrl = next(c for c in res["calls"]["consilience"] if c["tag"].endswith("controller"))
    assert "vote" not in ctrl["prompt"].split("Return JSON only")[1] and "- vote:" not in ctrl["prompt"]
    assert [t["action"] for t in res["method_state"]["trajectory"][:3]] == ["route", "seek_new_evidence",
                                                                             "clarify_disagreement"]


def test_tie_break_uses_confidence_then_benchmark_order(setup4):
    o = setup4.task.options
    names = setup4.names
    res = run_consilience(setup4, _model(setup4, [], lambda n, s: o[1] if n in names[:2] else o[0]), max_steps=0,
                          key="k")
    assert res["majority"] == o[0]  # 2-2 with equal confidence: the benchmark's first option


def test_belief_json_with_raw_newlines_in_a_string_parses():
    from echo.harness.consilience import _json
    text = '```json\n{\n  "belief": {"East Town": 1.0},\n  "best_answer": "East Town",\n  "one_sentence_evidence": "due to:\n  1) the tunnel"\n}\n```'
    assert _json(text)["best_answer"] == "East Town"

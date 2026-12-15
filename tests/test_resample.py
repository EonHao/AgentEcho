import json
import random

from echo.harness import orchestrator_worker as ow
from echo.harness import run_discussion
from echo.harness.consilience import run_consilience
from echo.llm import MockModel, resample
from echo.methods import make_method
from echo.tasks.multi import build_multi


def test_resample_stops_at_the_first_answer():
    model = MockModel(lambda m, k: None if "retry" not in k else "hi")
    tries = resample(model, [{"role": "user", "content": "x"}], key="k")
    assert [c.finish_reason for c in tries] == ["length", "stop"] and [k for _, k in model.calls] == ["k", "k|retry1"]
    assert len(resample(MockModel(lambda m, k: None), [{"role": "user", "content": "x"}], key="k")) == 3


def test_discussion_turn_truncated_without_text_is_resampled(setup4):
    def fn(messages, key):
        if "JSON format" in messages[-1]["content"]:
            return json.dumps({"vote": setup4.options[0], "rationale": "r"})
        return None if key.endswith("Person 2|r0") else "I hold a fact."
    res = run_discussion(setup4, make_method("default"), MockModel(fn), rounds=1, key="k", seed=0)
    assert res["turn_retries"] == 1 and res["vote_retries"] == 0
    assert all(m["text"] == "I hold a fact." for m in res["messages"])


def test_orchestrator_decider_retries_an_unparsed_vote(tasks):
    inst = build_multi(next(t for t in tasks if len(t.hidden) == 4), 3, 1, random.Random(0))
    model = MockModel(lambda m, k: json.dumps({"vote": inst.options[1], "rationale": "r"}) if k.endswith("retry1") else
                      (None if k.endswith("decider") else "hello"))
    res = ow.run_protocol(inst, {"name": "verbatim"}, model, key="k", seed=0)
    assert res["votes"] == [inst.options[1]] and res["retries"] == 1 and res["truncated"] == 1
    assert [c["attempt"] for c in res["calls"] if c["tag"] == "decider"] == [0, 1]


def test_consilience_counts_parse_failures_on_final_samples(setup4):
    def fn(messages, key):
        if key.endswith("controller"):
            return json.dumps({"action": "route"})
        if "|belief|" in key:
            return None if not key.endswith("retry1") else json.dumps({"belief": {setup4.options[0]: 1.0}})
        if key.endswith("score"):
            return json.dumps({"new_evidence_score": 0.5, "redundancy_score": 0.1})
        return "A fact."
    res = run_consilience(setup4, MockModel(fn), max_steps=1, key="k")
    assert res["parse_failures"] == 0 and res["retries"] == 2 * 4 and res["votes"] == [setup4.options[0]] * 4

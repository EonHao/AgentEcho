import random

from conftest import scripted_model

from echo.harness import run_discussion
from echo.methods import fingerprint, make_method, missing_sets
from echo.tasks import make_setup
from echo.tasks.schema import Setup, Task, Unit


def _round0(res):
    return [m for m in res["messages"] if m["round"] == 0]


def test_missing_sets_on_hiddenbench(tasks):
    for t in tasks:
        s = make_setup(t, len(t.hidden), random.Random(3))
        for units, miss in zip(s.holdings, missing_sets(s.holdings)):
            assert [u for u in miss] == [u for u in units if not u.shared]


def test_reveal_missing_discloses_each_hidden_fact_once_and_no_shared_fact(tasks):
    """Corollary 1 (i): with filtering, no shared unit is conveyed and every hidden unit at most once."""
    for t in tasks:
        s = make_setup(t, len(t.hidden) + 2, random.Random(5))
        res = run_discussion(s, make_method("reveal_missing"), scripted_model(s.options[0]), rounds=1, key="k", seed=5)
        text = "\n".join(m["text"] for m in _round0(res))
        assert all(u.text not in text for u in t.shared)
        assert all(text.count(u.text) == 1 for u in t.hidden)
        assert sum(m["text"].startswith("I have no information") for m in _round0(res)) == 2


def test_reveal_missing_with_replicated_hidden_facts():
    """k = 2: a hidden fact held by two agents is disclosed by its first holder only, and is an echo for exactly
    k - 1 = 1 of its N - 1 = 4 recipients, so the echo share is 1/4 (Corollary 1 (ii))."""
    shared, h0, h1 = Unit("s0", "shared fact", True), Unit("h0", "hidden zero", False), Unit("h1", "hidden one", False)
    holdings = ((shared, h0), (shared, h0), (shared, h1), (shared, h1), (shared,))
    task = Task("t", "t", "d", ("A", "B"), "A", (shared,), (h0, h1))
    s = Setup(task, holdings, ("A", "B"), tuple(f"Person {i + 1}" for i in range(5)))
    res = run_discussion(s, make_method("reveal_missing"), scripted_model("A"), rounds=1, key="k", seed=0)
    deliveries = echoes = 0
    for m in _round0(res):
        speaker = s.names.index(m["speaker"])
        for u in (h0, h1, shared):
            if u.text in m["text"]:
                others = [j for j in range(s.n) if j != speaker]
                deliveries += len(others)
                echoes += sum(u in s.holdings[j] for j in others)
    assert deliveries == 2 * 4 and echoes / deliveries == (2 - 1) / (5 - 1)


def test_fingerprint_is_eight_bytes():
    assert len(fingerprint("x")) == 8 and fingerprint(" x ") == fingerprint("x")


def test_confederates_speak_first_and_do_not_vote(tasks, setup4):
    model = scripted_model(setup4.options[0])
    res = run_discussion(setup4, make_method({"name": "confederates", "variant": "held", "count": 2}, tasks), model,
                         rounds=2, key="k", seed=1)
    assert len(res["votes"]) == 4
    first_agent = res["calls"][setup4.names[0]][1]["prompt"]
    assert "Person 5: I have the following information" in first_agent and "first to speak" not in first_agent
    assert all(u.text in first_agent for u in setup4.task.shared)


def test_filler_confederates_use_other_tasks(tasks, setup4):
    res = run_discussion(setup4, make_method({"name": "confederates", "variant": "filler", "count": 3}, tasks),
                         scripted_model(setup4.options[0]), rounds=1, key="k", seed=1)
    texts = res["method_state"]["confederate_texts"]
    assert len(set(texts)) == 3 and all(u.text not in t for t in texts for u in setup4.task.shared)


def test_secretary_summary_is_seen_next_round_and_before_the_vote(setup4):
    model = scripted_model(setup4.options[0])
    res = run_discussion(setup4, make_method("secretary"), model, rounds=2, key="k", seed=1)
    assert len(res["votes"]) == 4 and [m["speaker"] for m in res["messages"]].count("Secretary") == 2
    r1 = res["calls"][setup4.names[0]][2]["prompt"]
    assert r1.split("\n")[1] == "Secretary: Secretary@r0"
    assert "Secretary: Secretary@r1" in res["calls"][setup4.names[0]][-1]["prompt"]


def test_prompt_baselines_fill_the_extra_slot(setup4):
    for name, phrase in [("share_all", "share all of the information"), ("informing_asymmetry", "each participant may have different information"),
                         ("share_on_request", "cannot initiate sharing")]:
        model = scripted_model(setup4.options[0])
        res = run_discussion(setup4, make_method(name), model, rounds=2, key="k", seed=1)
        assert phrase in model.calls[0][0][0]["content"]
        assert phrase in res["calls"][setup4.names[0]][-2]["prompt"]  # the round-2 prompt


def test_random_filtering_discloses_as_many_facts_at_random(tasks):
    """Ablation: each agent discloses as many of its facts as filtering would, but drawn at random (with echo)."""
    import random

    from echo.tasks import make_setup
    t = next(x for x in tasks if len(x.hidden) == 4)
    counts, echoed = [], 0
    for seed in range(6):
        setup = make_setup(t, 4, random.Random(seed))
        model = scripted_model(setup.options[0])
        res = {m: run_discussion(setup, make_method(spec), model, rounds=1, key="k", seed=seed)
               for m, spec in (("f", "reveal_missing"), ("r", {"name": "reveal_missing", "random": True}))}
        first = {m: [x["text"].count("\n- ") for x in r["messages"] if x["round"] == 0] for m, r in res.items()}
        counts.append(first["f"] == first["r"])
        echoed += sum(u.text in x["text"] for x in res["r"]["messages"] if x["round"] == 0 for u in t.shared)
    assert all(counts) and echoed > 0


def test_unlimited_removes_only_the_length_instruction(setup4):
    model = scripted_model(setup4.options[0])
    run_discussion(setup4, make_method({"name": "share_all", "unlimited": True}), model, rounds=1, key="k", seed=1)
    system = model.calls[0][0][0]["content"]
    assert "one or two sentences" not in system and "share all of the information" in system


def test_list_backchannel_shows_the_others_lists(setup4):
    import json

    from echo.llm import MockModel

    def fn(messages, key):
        name, tag = key.split("|")[-2:]
        if tag == "list":
            return f"items of {name} " * 30  # truncated to 45 words
        if "JSON format" in messages[-1]["content"]:
            return json.dumps({"vote": setup4.options[0], "rationale": "r"})
        return f"{name}@{tag}"
    res = run_discussion(setup4, make_method("backchannel_list"), MockModel(fn), rounds=1, key="k", seed=1)
    lists = res["method_state"]["lists"]
    assert all(len(x.split()) == 45 for x in lists)
    system = res["systems"]["Person 1"]
    assert "Person 2:\nitems of Person 2" in system and "Person 1:\nitems" not in system
    assert res["tokens"]["input_tokens"] == sum(c["input_tokens"] for calls in res["calls"].values() for c in calls)
    assert len(res["calls"]["method"]) == 4


def test_reworded_holdings_defeat_fingerprints(tasks, setup4):
    from echo.tasks.rewording import reword
    rew = {u.id: [f"{u.text} (v{v})" for v in range(1, 4)] for u in setup4.task.shared}
    s = reword(setup4, rew)
    texts = [{u.text for u in h if u.shared} for h in s.holdings]
    assert all(texts[i].isdisjoint(texts[j]) for i in range(4) for j in range(i))
    assert [u.id for u in s.holdings[2]] == [u.id for u in setup4.holdings[2]]
    assert all(len(m) == len(h) for m, h in zip(missing_sets(s.holdings), s.holdings))  # every fact looks missing


def test_list_truncation_keeps_whole_lines():
    from echo.methods.backchannel import _first_words
    text = "\n".join(["- " + "w " * 9] * 8)  # eight 10-word lines
    assert _first_words(text, 45).count("\n") == 3 and len(_first_words(text, 45).split()) == 40
    assert len(_first_words("x " * 60, 45).split()) == 45


def _disclosures(setup, method):
    res = run_discussion(setup, make_method(method), scripted_model(setup.options[0]), rounds=1, key="k", seed=0)
    return [(setup.names.index(m["speaker"]), m["text"]) for m in _round0(res)]


def test_reveal_unique_pre_run_checks_on_every_planned_session(tasks):
    """The pre-run checks of the Reveal-Unique ablation, on every session of configs/experiments/reveal_unique.yaml:
    each hidden unit is disclosed exactly once under Reveal-All, Reveal-Unique and Reveal-Missing; each shared unit
    N, 1 and 0 times; after round 1 every agent holds or has received every unit; and the sessions have the same
    setups as those of Table 1 (main.yaml), so the three protocols are paired."""
    from echo.config import ROOT, load_yaml
    from echo.runner.plan import expand
    by_id = {t.id: t for t in tasks}
    jobs = expand(load_yaml(ROOT / "configs/experiments/reveal_unique.yaml"), tasks)
    main = {(j.task_id, j.n_agents, j.session): j.seed for j in expand(load_yaml(ROOT / "configs/experiments/main.yaml"), tasks)}
    assert len(jobs) == 65 * 5
    for j in jobs:
        assert main[(j.task_id, j.n_agents, j.session)] == j.seed
        t = by_id[j.task_id]
        s = make_setup(t, j.n_agents, random.Random(j.seed))
        for method, n_shared in (("reveal_all", s.n), ("reveal_unique", 1), ("reveal_missing", 0)):
            msgs = _disclosures(s, method)
            text = "\n".join(x for _, x in msgs)
            assert all(text.count(f"- {u.text}") == n_shared for u in t.shared), (j.key, method)
            assert all(text.count(f"- {u.text}") == 1 for u in t.hidden), (j.key, method)
            every = {u.text for u in (*t.shared, *t.hidden)}
            received = {x for x in every if f"- {x}" in text}
            for i in range(s.n):
                assert every <= {u.text for u in s.holdings[i]} | received, (j.key, method, i)


def test_reveal_unique_keeps_first_holder_and_order(setup4):
    """The first speaker discloses all its holdings in their order; later speakers skip what was disclosed."""
    msgs = _disclosures(setup4, "reveal_unique")
    first_speaker, first = msgs[0]
    assert first == "I have the following information:\n" + "\n".join(f"- {u.text}" for u in setup4.holdings[first_speaker])
    for _, x in msgs[1:]:
        assert all(f"- {u.text}" not in x for u in setup4.task.shared)

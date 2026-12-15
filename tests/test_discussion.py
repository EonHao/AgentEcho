"""The discussion reproduces the HiddenBench sim.py protocol."""
from conftest import scripted_model

from echo.harness import run_discussion
from echo.harness.prompts import facts_text, fill, template
from echo.methods import make_method

ROUNDS = 3


def _prompts(result, name):
    return {c["tag"]: c["prompt"] for c in result["calls"][name]}


def test_call_count_and_votes(setup4):
    model = scripted_model(setup4.options[0])
    res = run_discussion(setup4, make_method("default"), model, rounds=ROUNDS, key="k", seed=1)
    assert len(model.calls) == 4 + 4 * ROUNDS + 4
    assert res["votes"] == [setup4.options[0]] * 4 and res["majority"] == setup4.options[0]
    assert res["accuracy"] == float(setup4.options[0] == setup4.task.answer)
    assert res["parse_failures"] == 0 and len(res["messages"]) == 4 * ROUNDS


def test_system_prompt_is_the_hiddenbench_prompt(setup4):
    model = scripted_model(setup4.options[0])
    run_discussion(setup4, make_method("default"), model, rounds=1, key="k", seed=1)
    system = model.calls[0][0][0]["content"]
    assert system == fill(template("hiddenbench/system_prompt.txt"), description=setup4.task.description,
                          information=facts_text(setup4.holdings[0]), extra="")
    assert system.endswith("one or two sentences. ")


def test_round_one_is_sequential_with_initial_vote(setup4):
    res = run_discussion(setup4, make_method("default"), scripted_model(setup4.options[0]), rounds=ROUNDS, key="k", seed=1)
    names = setup4.names
    first = _prompts(res, names[0])["r0"]
    assert first == f"Your initial vote was: {setup4.options[0]}\nYour initial rationale was: {names[0]} vote0\n\n" \
                    "You are the first to speak."
    third = _prompts(res, names[2])["r0"]
    assert f"{names[0]}: {names[0]}@r0\n{names[1]}: {names[1]}@r0\nIt's your turn" in third
    assert f"{names[3]}@" not in third


def test_later_rounds_show_each_others_latest_message(setup4):
    res = run_discussion(setup4, make_method("default"), scripted_model(setup4.options[0]), rounds=ROUNDS, key="k", seed=1)
    names, n = setup4.names, setup4.n
    for r in range(1, ROUNDS):
        for i in range(n):
            order = [(i + d) % n for d in range(1, n)]
            lines = [f"{names[j]}: {names[j]}@r{r if j < i else r - 1}" for j in order]
            assert _prompts(res, names[i])[f"r{r}"] == fill(template("hiddenbench/user_prompt.txt"),
                                                           messages="\n".join(lines), extra="")


def test_final_vote_sees_last_round_and_history(setup4):
    model = scripted_model(setup4.options[0])
    res = run_discussion(setup4, make_method("default"), model, rounds=ROUNDS, key="k", seed=1)
    last = "\n".join(f"{n}: {n}@r{ROUNDS - 1}" for n in setup4.names)
    final = _prompts(res, setup4.names[1])[f"vote{ROUNDS}"]
    assert final.startswith(f"Previous messages from other people:\n{last}\nPlease decide")
    msgs, key = model.calls[-1]
    assert len(msgs) == 1 + 2 * ROUNDS + 1  # system, (user, assistant) per round, vote prompt


def test_tom_broadcasts_only_the_message(setup4):
    def fn(messages, key):
        name, tag = key.split("|")[-2:]
        if "JSON format" in messages[-1]["content"]:
            return f'{{"vote": "{setup4.options[0]}", "rationale": "r"}}'
        return f"Beliefs: secret {name}\nMessage: hello from {name}"
    from echo.llm import MockModel
    res = run_discussion(setup4, make_method("tom"), MockModel(fn), rounds=2, key="k", seed=1)
    assert all(m["text"].startswith("hello from") for m in res["messages"])
    assert "secret" not in _prompts(res, setup4.names[0])["r1"]


def test_tom_parser_takes_the_last_message_label(setup4):
    import random

    from echo.harness.discussion import Context
    from echo.methods import TheoryOfMind
    ctx = Context(setup4, None, "k", random.Random(0), 1)
    tom = TheoryOfMind()
    assert tom.broadcast(ctx, 0, "Belief state: from their message: they favour East\n**Message:** Go west.") == "Go west."
    assert tom.broadcast(ctx, 0, "no label here") == "no label here" and ctx.state["tom_unlabelled"] == 1

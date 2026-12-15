"""The HiddenBench discussion (sim.py in the authors' release), with method hooks.

Each agent gets the scenario and its shuffled facts in the system prompt and votes privately before the discussion.
In round 1 the agents speak in turn, each seeing the earlier round-1 messages and its own initial vote. In each later
round, every agent sees the latest message of every other speaker. After the last round each agent votes on its
history plus the messages of the last round.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..llm.base import ChatModel
from ..tasks.schema import Setup
from .agent import Agent
from .prompts import facts_text, fill, messages_text, template, with_turn
from .voting import majority

NO_DISCUSSION = ("No discussion has occurred yet. This is your initial vote based solely on the information available"
                 " to you.")


@dataclass
class Context:
    setup: Setup
    model: ChatModel
    key: str
    rng: random.Random
    rounds: int
    round: int = 0
    log: list[tuple[int, str, str]] = field(default_factory=list)  # (round, speaker, broadcast text)
    state: dict = field(default_factory=dict)                       # method state, stored with the result
    calls: list[dict] = field(default_factory=list)                 # model calls a method makes outside the turns


def run_discussion(setup: Setup, method, model: ChatModel, *, rounds: int, key: str, seed: int) -> dict:
    ctx = Context(setup, model, key, random.Random(f"method|{seed}"), rounds)  # independent of the setup's stream
    method.setup(ctx)
    options = ", ".join(setup.options)
    agents = [Agent(setup.names[i], method.system(ctx, i, fill(
        template("hiddenbench/system_prompt.txt"), description=setup.task.description,
        information=method.information(ctx, i) or facts_text(setup.holdings[i]), extra=method.extra(ctx, i))),
        model, key) for i in range(setup.n)]
    participants = method.participants(ctx)
    first = [p for p in participants if p.position == "first"]
    last = [p for p in participants if p.position == "last"]

    vote0 = template("hiddenbench/first_vote_prompt.txt")
    initial = [a.vote(fill(vote0, group_discussion=NO_DISCUSSION, possible_answers=options), setup.options, "vote0")
               for a in agents]

    latest: dict[str, str | None] = {}  # speaker -> message of its latest turn (None: silent)
    turn_of: dict[str, int] = {}         # speaker -> round of that message
    carried: list[tuple[str, str]] = []  # last-position participants' messages from the previous round
    for r in range(rounds):
        ctx.round = r
        said: list[tuple[str, str]] = []
        for p in first:
            if (text := p.speak(ctx, said)) is not None:
                said.append((p.name, text))
                latest[p.name], turn_of[p.name] = text, r
        for i, a in enumerate(agents):
            if r == 0:
                visible = list(said)
            else:
                order = [agents[(i + d) % setup.n].name for d in range(1, setup.n)]
                visible = carried + [(p.name, latest[p.name]) for p in first if latest.get(p.name) is not None] + \
                          [(n, latest[n]) for n in order if latest.get(n) is not None]
            visible = method.visible(ctx, i, visible)
            extra = method.extra(ctx, i)
            if r == 0:
                prefix = f"Your initial vote was: {initial[i][1]}\nYour initial rationale was: {initial[i][2]}\n\n"
                body = template("hiddenbench/first_user_prompt.txt") if not visible else \
                    fill(template("hiddenbench/user_prompt.txt"), messages=messages_text(visible), extra=extra)
                prompt = prefix + body
            else:
                prompt = fill(template("hiddenbench/user_prompt.txt"),
                              messages=messages_text(visible) if visible else "(none)", extra=extra)
            prompt = with_turn(prompt, method.turn(ctx, i))
            if not method.should_speak(ctx, i):
                latest[a.name] = None
                continue
            scripted = method.first_round_message(ctx, i) if r == 0 else None
            text = a.say(prompt, scripted, f"r{r}") if scripted is not None else a.chat(prompt, f"r{r}")
            a.calls[-1]["visible"] = [[n, r if n in dict(said) else turn_of[n]] for n, _ in visible]
            shown = method.broadcast(ctx, i, text)
            latest[a.name], turn_of[a.name] = shown, r
            if shown is not None:  # None: nothing of the message reaches the others
                said.append((a.name, shown))
        carried = []
        for p in last:
            if (text := p.speak(ctx, said)) is not None:
                said.append((p.name, text))
                carried.append((p.name, text))
                turn_of[p.name] = r
        ctx.log += [(r, n, t) for n, t in said]

    vote_t = template("hiddenbench/vote.txt")
    final = [a.vote(fill(vote_t, group_discussion=messages_text(said) or "(none)", possible_answers=options), setup.options,
                    f"vote{rounds}") for a in agents]
    for a in agents:  # every attempt of the final vote saw the last round
        for c in a.calls:
            if c["tag"] == f"vote{rounds}":
                c["visible"] = [[n, rounds - 1] for n, _ in said]
    return _summary(ctx, agents, participants, initial, final)


def _summary(ctx: Context, agents, participants, initial, final) -> dict:
    task = ctx.setup.task
    votes = [v for v, _, _ in final]
    winner, tied = majority(votes)
    calls = [c for a in agents for c in a.calls] + [c for p in participants for c in getattr(p, "calls", [])] + ctx.calls
    return {
        "n_agents": ctx.setup.n,
        "names": list(ctx.setup.names),
        "holdings": [[u.id for u in h] for h in ctx.setup.holdings],
        "holding_texts": [[u.text for u in h] for h in ctx.setup.holdings],
        "options": list(ctx.setup.options),
        "answer": task.answer,
        "ck_option": task.ck_option,
        "initial_votes": [v for v, _, _ in initial],
        "votes": votes,
        "accuracy": sum(v == task.answer for v in votes) / len(votes),
        "ck_share": None if task.ck_option is None else sum(v == task.ck_option for v in votes) / len(votes),
        "majority": winner,
        "majority_tied": tied,
        "majority_correct": winner == task.answer,
        "parse_failures": sum(v is None for v in votes) + sum(v is None for v, _, _ in initial),
        "vote_retries": sum(c.get("attempt", 0) > 0 for c in calls if "vote" in c),
        "turn_retries": sum(c.get("attempt", 0) > 0 for c in calls if "vote" not in c),
        "truncated": sum(c.get("finish_reason") == "length" for c in calls),
        "tokens": {k: sum(c.get(k, 0) for c in calls) for k in ("input_tokens", "output_tokens", "reasoning_tokens")},
        "messages": [{"round": r, "speaker": n, "text": t} for r, n, t in ctx.log],
        "systems": {a.name: a.history[0]["content"] for a in agents},
        "calls": {a.name: a.calls for a in agents} | {p.name: getattr(p, "calls", []) for p in participants}
                 | ({"method": ctx.calls} if ctx.calls else {}),
        "method_state": ctx.state,
    }

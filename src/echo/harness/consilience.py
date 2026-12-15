"""Consilience (Babu et al., 2026, arXiv 2608.20564) with the LLM controller, non-conformal, as in their Table 3:
"LLM" (no vote action, the default here) or "LLM+Vote" (`vote=True`). All prompts are the templates of the paper's
Appendix F (prompts/baselines/consilience_*.txt).

Each step: every agent reports its belief over the options; the state s_t = [H, D, R, G, C, P] is computed (Eq. 3);
the controller (the same model) chooses an action; routing picks the speaker (Eqs. 7-8): the agent whose belief
diverges most from the mean (JSD) for challenge and clarify, the agent with the fewest messages for seek-evidence and
route, ties to the lowest index; the speaker answers with the action's instruction on top of the public transcript;
the message is scored for new evidence and redundancy. The run stops on vote or after `max_steps`. Each agent's final
belief gives its vote (best answer, else its most likely option); the group decision is the plurality, ties broken by
summed confidence and then by the benchmark's option order (Section 4.2). K in the premature-consensus indicator is
the number of options, as in the normalization of H. Not stated in the paper and chosen here: R is the mean of the
LLM redundancy score and lexical overlap, the share of the message's content words (four letters or more, minus a
short stoplist) that already occur in earlier messages.
"""
from __future__ import annotations

import json
import math
import re

from ..llm.base import ChatModel, resample
from ..tasks.schema import Setup
from .prompts import fill, template
from .voting import match_option

ACTIONS = ("challenge", "clarify_disagreement", "seek_new_evidence", "route", "vote")
INSTRUCTIONS = {
    "challenge": "The current leading option is {lead}. State any evidence that could support or challenge {lead}. "
                 "If your information rules out another option, say so clearly.",
    "clarify_disagreement": "Your belief differs from the group. Explain the evidence behind your view, especially "
                            "any fact that rules out an option.",
    "seek_new_evidence": "Share one new decision-relevant fact. Focus on facts that eliminate or support an option. "
                         "Avoid repeating the transcript.",
    "route": "Contribute one concise piece of decision-relevant evidence. If possible, explain which option it "
             "supports or rules out.",
}
_OBJECT = re.compile(r"\{.*\}", re.S)
_WORD = re.compile(r"[a-z]{4,}")
_STOP = {"that", "this", "with", "from", "have", "they", "their", "there", "which", "would", "should", "could", "about",
         "because", "also", "than", "then", "them", "were", "will", "your", "what", "when", "only", "into", "more",
         "most", "some", "such", "these", "those", "been", "being", "each", "other", "while", "since", "does"}
_ALIASES = {"clarify": "clarify_disagreement", "seek_evidence": "seek_new_evidence", "seeknewevidence": "seek_new_evidence",
            "seek": "seek_new_evidence", "clarifydisagreement": "clarify_disagreement"}


def _json(text: str) -> dict:
    m = _OBJECT.search(text or "")
    try:
        obj = json.loads(m.group(0), strict=False) if m else {}  # raw newlines inside strings
    except json.JSONDecodeError:
        obj = {}
    return obj if isinstance(obj, dict) else {}


def _number(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _belief(obj: dict, options) -> list[float]:
    raw = obj.get("belief") if isinstance(obj.get("belief"), dict) else {}
    p = [0.0] * len(options)
    for k, v in raw.items():
        o, x = match_option(k, options), _number(v)
        if o is not None and x is not None and x > 0:
            p[options.index(o)] += x
    if sum(p) == 0:  # no usable belief: all mass on the best answer, else uniform
        best = match_option(obj.get("best_answer"), options)
        p = [1.0 if o == best else 0.0 for o in options] if best else [1.0] * len(options)
    total = sum(p)
    return [x / total for x in p]


def _action(text) -> str:
    a = re.sub(r"[\s\-]+", "_", str(text or "").strip().lower()).strip("._\"'")
    return _ALIASES.get(a.replace("_", "") if a.replace("_", "") in _ALIASES else a, a)


def _entropy(p) -> float:
    return -sum(x * math.log(x) for x in p if x > 0)


def _jsd(p, q) -> float:
    m = [(a + b) / 2 for a, b in zip(p, q)]
    kl = lambda a, b: sum(x * math.log(x / y) for x, y in zip(a, b) if x > 0)
    return (kl(p, m) + kl(q, m)) / 2


def _overlap(message: str, earlier: list[str]) -> float:
    words = {w for w in _WORD.findall(message.lower()) if w not in _STOP}
    seen = {w for m in earlier for w in _WORD.findall(m.lower())}
    return len(words & seen) / len(words) if words else 0.0


def _score(x) -> float:
    return min(1.0, max(0.0, float(x))) if isinstance(x, (int, float)) else 0.0


def run_consilience(setup: Setup, model: ChatModel, *, max_steps: int, key: str, vote: bool = False) -> dict:
    task, options, n = setup.task, list(setup.options), setup.n
    opts, opts_list = ", ".join(options), "\n".join(f"- {o}" for o in options)
    bullets = lambda units: "\n".join(f"- {u.text}" for u in units) or "- (none)"
    agents = [fill(template("baselines/consilience_agent.txt"), name=setup.names[i], description=task.description,
                   options_list=opts_list, shared=bullets([u for u in h if u.shared]),
                   private=bullets([u for u in h if not u.shared])) for i, h in enumerate(setup.holdings)]
    controller_t = fill(template("baselines/consilience_controller.txt"),
                        vote_action="\n- vote: end the discussion now and collect every agent's final vote." if vote else "",
                        vote_choice=", vote" if vote else "")
    transcript: list[tuple[str, str]] = []
    counts = [0] * n
    calls: list[dict] = []
    trajectory: list[dict] = []
    R = G = 0.0

    def call(prompt: str, tag: str) -> str:
        tries = resample(model, [{"role": "user", "content": prompt}], key=f"{key}|{tag}")
        calls.extend({"tag": tag, "prompt": prompt, **c.to_dict(), "attempt": a, "final": a == len(tries) - 1}
                     for a, c in enumerate(tries))
        return tries[-1].text

    def public() -> str:
        return "\n".join(f"{s}: {m}" for s, m in transcript) or "(empty transcript)"

    def beliefs(step: int) -> list[dict]:
        out = []
        for i in range(n):
            obj = _json(call(fill(agents[i], transcript=public()) + fill(template("baselines/consilience_belief.txt"),
                                                                          options=opts),
                             f"s{step}|belief|{setup.names[i]}"))
            p = _belief(obj, options)
            best = match_option(obj.get("best_answer"), options) or options[max(range(len(p)), key=lambda k: p[k])]
            out.append({"p": p, "best": best, "confidence": _score(_number(obj.get("confidence"))),
                        "needs_more": bool(obj.get("needs_more_information"))})
        return out

    step = 0
    while True:
        b = beliefs(step)
        mean = [sum(x["p"][k] for x in b) / n for k in range(len(options))]
        H = _entropy(mean) / math.log(len(options))
        D = sum(_jsd(x["p"], mean) for x in b) / n
        lead = max(range(len(options)), key=lambda k: (mean[k], -k))
        P = mean[lead] * (1 - G) if mean[lead] > 0.70 and G < 0.30 and step < len(options) + 2 else 0.0  # t < K + 2
        state = {"H": round(H, 4), "D": round(D, 4), "R": round(R, 4), "G": round(G, 4),
                 "C": round(sum(len(m.split()) for _, m in transcript) / 1000, 4), "P": round(P, 4)}
        record = {"step": step, "state": state, "mean_belief": [round(x, 4) for x in mean],
                  "beliefs": [{"best": x["best"], "confidence": x["confidence"]} for x in b]}
        trajectory.append(record)
        if step >= max_steps:
            break
        raw = _json(call(fill(controller_t, description=task.description, options_list=opts_list,
                              transcript=public(), state=json.dumps(state), round=str(step + 1),
                              beliefs=json.dumps({setup.names[i]: {"belief": {o: round(q, 3) for o, q in zip(options, x["p"])},
                                                                   "best_answer": x["best"], "confidence": x["confidence"]}
                                                  for i, x in enumerate(b)}),
                              counts=json.dumps(dict(zip(setup.names, counts)))), f"s{step}|controller")).get("action")
        action = _action(raw)
        record["raw_action"] = raw
        if action not in ACTIONS or (action == "vote" and not vote):
            action = "route"
        record["action"] = action
        if action == "vote":
            break
        if action in ("challenge", "clarify_disagreement"):
            speaker = max(range(n), key=lambda i: (_jsd(b[i]["p"], mean), -i))
        else:
            speaker = min(range(n), key=lambda i: (counts[i], i))
        instruction = INSTRUCTIONS[action].format(lead=options[lead])
        before = public()
        message = call(fill(agents[speaker], transcript=before) +
                       fill(template("baselines/consilience_speak.txt"), instruction=instruction),
                       f"s{step}|speak|{setup.names[speaker]}").strip()
        scored = _json(call(fill(template("baselines/consilience_score.txt"), options=opts, transcript=before,
                                 message=message), f"s{step}|score"))
        G = _score(_number(scored.get("new_evidence_score")))
        R = (_score(_number(scored.get("redundancy_score"))) + _overlap(message, [m for _, m in transcript])) / 2
        transcript.append((setup.names[speaker], message))
        counts[speaker] += 1
        record.update(speaker=setup.names[speaker], instruction=instruction)
        step += 1

    final = trajectory[-1]["beliefs"]
    votes = [x["best"] for x in final]
    tally = {o: [sum(v == o for v in votes), sum(x["confidence"] for x in final if x["best"] == o)] for o in set(votes)}
    winner = max(tally, key=lambda o: (*tally[o], -task.options.index(o))) if tally else None
    return {
        "n_agents": n, "names": list(setup.names), "holdings": [[u.id for u in h] for h in setup.holdings],
        "options": options, "answer": task.answer, "ck_option": task.ck_option, "votes": votes,
        "accuracy": sum(v == task.answer for v in votes) / n,
        "ck_share": None if task.ck_option is None else sum(v == task.ck_option for v in votes) / n,
        "majority": winner, "majority_correct": winner == task.answer,
        "parse_failures": sum(c["final"] and c["tag"].split("|")[-2:-1] == ["belief"] and not _json(c["text"])
                              for c in calls),
        "truncated": sum(c.get("finish_reason") == "length" for c in calls),
        "retries": sum(c["attempt"] > 0 for c in calls),
        "tokens": {k: sum(c.get(k, 0) for c in calls) for k in ("input_tokens", "output_tokens", "reasoning_tokens")},
        "messages": [{"round": i, "speaker": s, "text": m} for i, (s, m) in enumerate(transcript)],
        "calls": {"consilience": calls}, "method_state": {"trajectory": trajectory, "steps": step, "vote": vote},
    }

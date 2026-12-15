"""Orchestrator–worker harness (paper §4.7; the relay dose-response of §4.5): N - 1 workers each send one message to a
decider, which votes.

Method spec: {name: protocol, n, k} for HB-Multi or {name: protocol, e, variant} for HB-Echo, with optional
`backchannel`, `random_keep: true` (verbatim, kv_int4), `ratio` (kvcomm) and `m` (latentmas). Protocols:
  verbatim   the worker forwards its facts as a fixed list;
  summary    the worker writes a message of at most 45 words (truncated to 45 words);
  kv_full, kv_int4, kvcomm   the worker's fact list relayed as KV (open models in process only);
  latentmas  the workers read the summary prompt and think m latent steps each, chained (latent/latentmas.py);
  alone      no worker speaks: the decider alone, paired with the other protocols (it holds the same facts).
The decider's system message is the task description and its user turn (prompts/orchestrator_worker/decider.txt) holds
the messages, then its own facts, then the vote instruction. Everything before the messages is public, so a worker
that computes its span after it learns nothing of the decider's holdings: KV relay is receiver-blind as in text.

Back-channel (§3.3, `backchannel: true`): filtering. Before worker i speaks, the decider sends the fingerprints of the
units it holds or has received; the worker relays only the others (a summary is written from them alone), and a
worker with nothing left sends nothing. A relay the decider cannot fingerprint (KV, summary) carries an 8-byte
manifest of its units, except the last one. Random keep: as many units as filtering keeps, drawn uniformly from all
the workers' units, without the back-channel.
"""
from __future__ import annotations

import hashlib
import json
import random
import threading

from ..config import ROOT
from ..llm.base import resample
from ..methods.backchannel import FINGERPRINT_BYTES, fingerprint
from ..methods.base import disclosure
from ..tasks.multi import Multi, build_echo, build_multi
from .agent import VOTE_ATTEMPTS
from .prompts import facts_text, fill, messages_text, template
from .voting import parse_vote

TEXT_PROTOCOLS = ("verbatim", "summary", "alone")
KV_PROTOCOLS = ("kv_full", "kv_int4", "kvcomm", "latentmas")
SUMMARY_WORDS = 45
LABEL = "I have the following information:\n"
KVCOMM_DIR = ROOT / "results" / "calibration" / "kvcomm"
_kvcomm_lock = threading.Lock()


def make_instance(spec: dict, task, pool, rng: random.Random) -> Multi:
    if "e" in spec:
        return build_echo(task, int(spec["e"]), spec.get("variant", "base"), pool, rng)
    return build_multi(task, int(spec["n"]), int(spec.get("k", 1)), rng)


def decider_prompt(inst: Multi) -> tuple[str, str]:
    """(system message, user turn with %group_discussion% still open)."""
    return inst.task.description, fill(template("orchestrator_worker/decider.txt"), information=facts_text(inst.decider),
                                       possible_answers=", ".join(inst.options))


def worker_chat(inst: Multi, units) -> list[dict]:
    """A summary (or LatentMAS) worker's chat: the HiddenBench system prompt with its facts, and the message turn."""
    system = fill(template("hiddenbench/system_prompt.txt"), description=inst.task.description,
                  information=facts_text(units), extra="")
    return [{"role": "system", "content": system}, {"role": "user", "content": template("orchestrator_worker/worker_turn.txt")}]


def backchannel(inst: Multi) -> tuple[list[list], int, int]:
    """Filtering -> (units each worker keeps, reverse bytes, units named in the forward manifests)."""
    held = {fingerprint(u.text) for u in inst.decider}
    keeps, rev = [], 0
    for units in inst.workers:
        rev += FINGERPRINT_BYTES * len(held)
        keep, mine = [], set()
        for u in units:
            f = fingerprint(u.text)
            if f not in held and f not in mine:
                keep.append(u)
                mine.add(f)
        keeps.append(keep)
        held |= mine
    return keeps, rev, sum(len(k) for k in keeps[:-1])


def random_keep(inst: Multi, n_keep: int, seed: int) -> list[list]:
    pool = [(i, j) for i, w in enumerate(inst.workers) for j in range(len(w))]
    draw = sorted(random.Random(f"randkeep:{seed}").sample(pool, min(n_keep, len(pool))))
    return [[inst.workers[i][j] for i2, j in draw if i2 == i] for i in range(len(inst.workers))]


def echo_counts(inst: Multi, sent: list[list]) -> dict:
    """Of the units conveyed (a set per message): how many the decider held, and how many an earlier message had
    conveyed."""
    decider, before = {fingerprint(u.text) for u in inst.decider}, set()
    out = {"sent": 0, "held_by_decider": 0, "sent_before": 0}
    for units in sent:
        mine = {fingerprint(u.text) for u in units}
        out["sent"] += len(mine)
        out["held_by_decider"] += len(mine & decider)
        out["sent_before"] += len((mine - decider) & before)
        before |= mine
    out["share"] = (out["held_by_decider"] + out["sent_before"]) / out["sent"] if out["sent"] else 0.0
    return out


def run_job(job, task, model, pool) -> dict:
    spec = dict(job.method) if isinstance(job.method, dict) else {"name": job.method}
    inst = make_instance(spec, task, pool, random.Random(job.seed))
    return run_protocol(inst, spec, model, key=job.key, seed=job.seed, pool=pool)


def run_protocol(inst: Multi, spec: dict, model, *, key: str, seed: int, pool=()) -> dict:
    name = spec["name"]
    if name not in TEXT_PROTOCOLS + KV_PROTOCOLS:
        raise KeyError(f"unknown protocol {name}")
    bc = bool(spec.get("backchannel"))
    if name in KV_PROTOCOLS and not hasattr(model, "lm"):
        raise ValueError(f"protocol {name} needs an in-process model (echo.latent.load_hf_model); "
                         f"{model.name} is a chat endpoint")
    rev = manifest = 0
    if bc:
        keeps, rev, manifest = backchannel(inst)
    else:
        keeps = [list(w) if name != "alone" else [] for w in inst.workers]
        if spec.get("random_keep"):
            keeps = random_keep(inst, sum(len(k) for k in backchannel(inst)[0]), seed)
    names, task, calls, detail = inst.names, inst.task, [], {}
    speaking = [(i, units) for i, units in enumerate(keeps) if units]
    system, user_t = decider_prompt(inst)
    sent = []
    if name == "summary":
        sent = [(names[i + 1], _summary(model, worker_chat(inst, units), key=f"{key}|w{i + 1}", calls=calls))
                for i, units in speaking]
        sent = [(s, m) for s, m in sent if m]
    elif name in ("verbatim", "kv_full", "kv_int4", "kvcomm"):
        sent = [(names[i + 1], disclosure(units)) for i, units in speaking]
    if name == "latentmas":
        from ..latent.latentmas import STEPS, run_latentmas
        prompt = fill(user_t, group_discussion=template("orchestrator_worker/latent_messages.txt") if speaking else "(none)")
        c, detail = run_latentmas(model, [worker_chat(inst, units) for _, units in speaking],
                                  [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                                  m=int(spec.get("m", STEPS)), key=f"{key}|decider")
        forward = detail["bytes"]
    elif name in KV_PROTOCOLS and sent:
        from ..latent import channel as kv
        msgs = [(names[i + 1], LABEL, [u.text for u in units]) for i, units in speaking]
        segs = kv.decider_segments(model, system, user_t, msgs)
        rank = kvcomm_ranking(model, task.fold, pool) if name == "kvcomm" else None
        c, detail = kv.run_kv(model, segs, name, key=f"{key}|decider", layers_rank=rank, ratio=spec.get("ratio"))
        forward = detail["bytes"]
        prompt = fill(user_t, group_discussion=kv.pasted_text(msgs))
    else:
        prompt = fill(user_t, group_discussion=messages_text(sent) or "(none)")
        tries = resample(model, [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                         key=f"{key}|decider", attempts=VOTE_ATTEMPTS,
                         ok=lambda x: parse_vote(x.text, inst.options)[0] is not None)
        calls += [{"tag": "decider", "prompt": prompt, **x.to_dict(), "attempt": a} for a, x in enumerate(tries[:-1])]
        c = tries[-1]
        forward = len(messages_text(sent).encode())
    if bc and name != "verbatim":
        forward += FINGERPRINT_BYTES * manifest
    calls.append({"tag": "decider", "prompt": prompt, **c.to_dict(), "attempt": sum(x["tag"] == "decider" for x in calls)})
    vote, raw, rationale = parse_vote(c.text, inst.options)
    return {
        "n_agents": inst.n, **{k: inst.meta[k] for k in ("k", "e", "variant", "filler_tasks") if k in inst.meta},
        "protocol": name, "backchannel": bc,
        "random_keep": bool(spec.get("random_keep")), "names": list(names), "decider_units": [u.id for u in inst.decider],
        "worker_units": [[u.id for u in w] for w in inst.workers], "units_sent": [[u.id for u in k] for k in keeps],
        "options": list(inst.options), "answer": task.answer, "ck_option": task.ck_option,
        "votes": [vote], "raw_votes": [raw], "rationale": rationale, "accuracy": float(vote == task.answer),
        "ck_share": None if task.ck_option is None else float(vote == task.ck_option),
        "majority": vote, "majority_correct": vote == task.answer, "parse_failures": int(vote is None),
        "truncated": sum(x.get("finish_reason") == "length" for x in calls),
        "retries": sum(x.get("attempt", 0) > 0 for x in calls),
        "tokens": {k: sum(x.get(k, 0) for x in calls) for k in ("input_tokens", "output_tokens", "reasoning_tokens")},
        "bytes": {"forward": forward, "reverse": rev},
        "echo": None if name == "summary" else echo_counts(inst, keeps),
        "messages": [{"speaker": s, "text": m} for s, m in sent], "calls": calls, "relay": detail,
    }


def _summary(model, chat: list[dict], *, key: str, calls: list) -> str:
    tries = resample(model, chat, key=key)
    calls += [{"tag": key.rsplit("|", 1)[-1], "system": chat[0]["content"], "prompt": chat[-1]["content"],
               **c.to_dict(), "attempt": a} for a, c in enumerate(tries)]
    return " ".join(tries[-1].text.split()[:SUMMARY_WORDS])


def kvcomm_ranking(model, fold: int, pool) -> list[int]:
    """KVComm layer ranking of `model`, calibrated on single-worker episodes of tasks outside `fold`; cached under a
    hash of everything the calibration depends on."""
    import torch

    from ..latent import channel as kv
    from ..latent import kvcomm as kc
    from ..latent.relay import prefill_worker
    config = [template("orchestrator_worker/decider.txt"), LABEL, kc.CALIBRATION_ITEMS, kc.ALPHA, kc.SIGMA,
              getattr(model.lm.model.config, "_name_or_path", ""), model.render([{"role": "user", "content": "x"}])]
    path = KVCOMM_DIR / model.name / f"fold{fold}_{hashlib.sha256(json.dumps(config).encode()).hexdigest()[:10]}.json"
    with _kvcomm_lock:
        if path.exists():
            return json.loads(path.read_text())["ranking"]
        tasks = sorted((t for t in pool if t.fold != fold), key=lambda t: t.id)
        random.Random(f"kvcomm|fold{fold}").shuffle(tasks)
        imps = []
        for t in tasks[:kc.CALIBRATION_ITEMS]:
            inst = build_multi(t, 2, 1, random.Random(f"kvcomm|{t.id}"))
            segs = kv.decider_segments(model, *decider_prompt(inst), [(inst.names[1], LABEL, [u.text for u in inst.workers[0]])])
            (label, units), = segs.spans
            with model.lock:
                st = prefill_worker(model.lm, torch.tensor(segs.header), torch.tensor(label + [x for u in units for x in u]),
                                    len(segs.header), len(label), [len(u) for u in units])
                imps.append(kc.layer_importance(model.lm, st, segs.tail, int(st.positions.max()) + 1))
        rank = kc.ranking(imps)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model": model.name, "fold": fold, "tasks": [t.id for t in tasks[:kc.CALIBRATION_ITEMS]],
                                    "importance": torch.stack(imps).mean(0).tolist(), "ranking": rank}, indent=1))
        return rank

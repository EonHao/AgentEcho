"""BANDMAS (Dong and Lin, 2026, arXiv 2608.00458), static mode with the causal score (their best row in Table I),
following the paper and its code (bandmas_mvp: packetizer.py, ci_predictor.py, transport_accounting.py,
profile_generated_packet_values.py).

Producers write under the paper's structured contract (Claim / Evidence / Uncertainty / Request with word limits),
so packets are typed; packetization, packet types, features, size buckets and the ShrunkMeanCIPredictor (alpha = 6)
follow the code. A packet's wire cost is its compact JSONL frame, as in transport_accounting. Admission is static and
greedy by (-score, packet id) under C_wire = floor(beta * B_full) with beta = 0.5 (the main operating point), where
B_full is the session's full traffic. The discussion delivers messages as they are written, so the cap is applied
online: when a message arrives, the cap is beta times the full traffic so far, and bytes not spent earlier carry
over. The filter sits between an agent and the others: the agent keeps its whole message in its history, the others
receive the admitted packets, and a message with no admitted packet is not delivered.

Replay valuation (calibration): on default sessions written under the contract, Delta(p) = (Delta_suf + Delta_nec) / 2
with U = the share of agents voting correctly, Delta_nec = U(all) - U(all but p) and Delta_suf = U(only p) - U(none),
each U from a fresh final vote of every agent on its own history with the other agents' messages filtered. The
replay holds the rest of the discussion fixed and re-runs only the final vote (the paper replays its single receiver
call). U replaces the paper's task-plus-evidence utility, since HiddenBench has no evidence ids. Only `max_packets`
packets per session are replayed, for cost; the paper replays all.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..config import ROOT
from ..harness.prompts import fill, messages_text, template, with_turn
from ..harness.voting import parse_vote
from .base import Method

ALPHA, BETA = 6.0, 0.5
LABELS_DIR = ROOT / "results" / "calibration" / "bandmas"
_LABEL_SPLIT = re.compile(r"(?i)(?=(?:claim|evidence|uncertainty|request|remediation|observation|hypothesis)\s*:)")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
MARKERS = {"bug": ("bug", "fix", "wrong", "error", "incorrect"), "test": ("test", "assert", "edge case", "case"),
           "unc": ("maybe", "uncertain", "risk", "confidence")}
_TYPE_KEYWORDS = (("correction", ("bug", "wrong", "fix", "error", "incorrect")),
                  ("evidence", ("evidence", "because", "log", "trace", "result")),
                  ("uncertainty", ("uncertain", "confidence", "maybe", "risk")),
                  ("request", ("please", "check", "inspect", "verify")),
                  ("state_update", ("done", "completed", "finished")))
_LABELS = ("claim", "evidence", "uncertainty", "request", "remediation", "observation", "hypothesis")
_LABEL_TYPES = {"remediation": "claim", "observation": "claim", "hypothesis": "claim"}
LENGTH_SENTENCE = "Keep your response concise—just one or two sentences. "


def packetize(text: str) -> list[str]:
    """_semantic_segments: split at field labels, else at sentence ends; chunks under three words join the previous
    chunk. Markdown bold is dropped first, since some models write the labels as **Claim:**."""
    text = " ".join(text.replace("**", " ").split())
    chunks = [c.strip() for c in _LABEL_SPLIT.split(text) if c.strip()]
    if len(chunks) <= 1:
        chunks = [c for c in _SENTENCE.split(text) if c]
    packets: list[str] = []
    for c in chunks:
        if packets and len(c.split()) < 3:
            packets[-1] += " " + c
        else:
            packets.append(c)
    return packets


def packet_type(packet: str) -> str:
    """_packet_type: the label before the first colon, else the first matching keyword group, else claim."""
    head, sep, _ = packet.partition(":")
    label = head.strip().lower()
    if sep and label in _LABELS:
        return _LABEL_TYPES.get(label, label)
    low = packet.lower()
    for kind, words in _TYPE_KEYWORDS:
        if any(w in low for w in words):
            return kind
    return "claim"


def _bucket(value: float, thresholds) -> int:
    """The code's _bucket: the index of the first threshold the value does not exceed."""
    for i, t in enumerate(thresholds):
        if value <= t:
            return i
    return len(thresholds)


def features(packet: str, sender: int, round_: int) -> dict:
    """The predictor's features. The turn is the round index; in the authors' code the turn parse fails on their
    segment ids and is always 0 (their spec's open question 3)."""
    low = packet.lower()
    return {"type": packet_type(packet), "route": f"{sender}->all",
            **{k: any(m in low for m in v) for k, v in MARKERS.items()},
            "size": _bucket(len(packet.encode()), (64, 128, 256, 512)), "turn": _bucket(round_, (1, 2, 3))}


def packet_id(task: str, sender: int, round_: int, index: int, content: str) -> str:
    return hashlib.sha1(f"{task}:{sender}:all:{round_}:{index}:{content}".encode()).hexdigest()[:12]


def frame_bytes(task: str, sender: int, round_: int, index: int, content: str) -> int:
    """serialize_transmitted_packet_batch: every semantic packet is its own compact JSONL frame."""
    frame = {"d": f"turn-{round_}:segment-{index}", "k": "packet_batch", "m": f"{task}:{sender}:{round_}",
             "p": [{"c": content, "i": index, "y": packet_type(content)}], "r": "all", "s": f"agent-{sender}",
             "t": task, "v": "a1"}
    return len((json.dumps(frame, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n").encode())


class ShrunkMean:
    """ShrunkMeanCIPredictor: each cell's mean shrunk toward its parent with weight alpha, over the hierarchy
    type, route -> type x route; type -> type x markers; both -> the full feature cell."""

    def __init__(self, rows: list[tuple[dict, float]], alpha: float = ALPHA):
        self.alpha = alpha
        self.mean = float(np.mean([v for _, v in rows])) if rows else 0.0
        self.stats: dict = defaultdict(lambda: [0, 0.0])
        for f, v in rows:
            for cell in self._cells(f).values():
                self.stats[cell][0] += 1
                self.stats[cell][1] += v

    @staticmethod
    def _cells(f: dict) -> dict:
        marks = (f["bug"], f["test"], f["unc"])
        return {"type": ("type", f["type"]), "route": ("route", f["route"]),
                "type_route": ("type_route", f["type"], f["route"]), "marker": ("marker", f["type"], *marks),
                "full": ("full", f["type"], f["route"], *marks, f["size"], f["turn"])}

    def _shrunk(self, cell, prior: float) -> float:
        n, total = self.stats.get(cell, (0, 0.0))
        return prior if n == 0 else (total + self.alpha * prior) / (n + self.alpha)

    def predict(self, f: dict) -> float:
        c = self._cells(f)
        type_prior, route_prior = self._shrunk(c["type"], self.mean), self._shrunk(c["route"], self.mean)
        type_route = self._shrunk(c["type_route"], (type_prior + route_prior) / 2)
        marker = self._shrunk(c["marker"], type_prior)
        return self._shrunk(c["full"], (type_route + marker) / 2)


def admit(ids: list[str], sizes: list[int], scores: list[float], cap: int) -> list[int]:
    """Static admission: rank by (-score, packet id), admit while the bytes stay within the cap; a packet that does
    not fit costs nothing and the scan continues. Returns the admitted positions in message order."""
    kept, used = [], 0
    for k in sorted(range(len(ids)), key=lambda k: (-scores[k], ids[k])):
        if used + sizes[k] <= cap:
            kept.append(k)
            used += sizes[k]
    return sorted(kept)


def labels_path(model: str) -> Path:
    return LABELS_DIR / model / "labels.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    """Rows by key (a row written twice by a rerun counts once); lines cut by an interruption are skipped."""
    rows = {}
    if path.exists():
        for line in path.open():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[r["key"]] = r
    return list(rows.values())


def load_predictor(model: str, fold: int, rounds: int) -> ShrunkMean:
    """Fitted on the replay labels of the tasks outside `fold`, from sessions with the same number of rounds."""
    rows = [r for r in read_jsonl(labels_path(model)) if r["fold"] != fold and r["rounds"] == rounds]
    if not rows:
        raise ValueError(f"no BANDMAS labels for {model} with {rounds} rounds outside fold {fold}")
    return ShrunkMean([(r["features"], r["value"]) for r in rows])


def label_diagnostics(model: str, rounds: int) -> dict:
    """Shares of positive, zero and negative labels and the cross-fitted Spearman correlation between the
    predictor and the labels (the paper's Table III)."""
    from scipy.stats import spearmanr
    rows = [r for r in read_jsonl(labels_path(model)) if r["rounds"] == rounds]
    values = np.array([r["value"] for r in rows])
    preds = np.array([ShrunkMean([(x["features"], x["value"]) for x in rows if x["fold"] != r["fold"]])
                      .predict(r["features"]) for r in rows])
    rho = spearmanr(preds, values).statistic if len(set(values)) > 1 and len(set(preds)) > 1 else float("nan")
    return {"labels": len(rows), "positive": float((values > 0).mean()), "zero": float((values == 0).mean()),
            "negative": float((values < 0).mean()), "cross_fitted_spearman": float(rho)}


class BandmasContract(Method):
    """Producers write under BANDMAS's structured contract instead of HiddenBench's length instruction; every packet
    is delivered (the full traffic, used for profiling). The contract is a rule for messages, so it comes with each
    turn prompt and the length sentence leaves the system prompt; in the system prompt, small models also wrote their
    JSON votes in the contract format."""
    name = "bandmas_full"

    def system(self, ctx, i, text):
        return text.replace(LENGTH_SENTENCE, "")

    def turn(self, ctx, i):
        return template("baselines/bandmas_contract.txt")


class Bandmas(BandmasContract):
    name = "bandmas"

    def __init__(self, predictor: ShrunkMean | None = None, beta: float = BETA):
        self.predictor, self.beta = predictor, beta

    def setup(self, ctx):
        if self.predictor is None:
            self.predictor = load_predictor(ctx.model.name, ctx.setup.task.fold, ctx.rounds)
        ctx.state["bandmas"] = {"full_bytes": 0, "sent_bytes": 0, "messages": []}

    def broadcast(self, ctx, i, text):
        st, task = ctx.state["bandmas"], ctx.setup.task.id
        packets = packetize(text)
        ids = [packet_id(task, i, ctx.round, k, p) for k, p in enumerate(packets)]
        sizes = [frame_bytes(task, i, ctx.round, k, p) for k, p in enumerate(packets)]
        scores = [self.predictor.predict(features(p, i, ctx.round)) for p in packets]
        st["full_bytes"] += sum(sizes)
        cap = max(1, int(self.beta * st["full_bytes"])) - st["sent_bytes"]
        kept = admit(ids, sizes, scores, cap)
        st["sent_bytes"] += sum(sizes[k] for k in kept)
        st["messages"].append({"round": ctx.round, "speaker": i, "types": [packet_type(p) for p in packets],
                               "kept": kept, "scores": [round(x, 4) for x in scores], "cap": cap})
        return " ".join(packets[k] for k in kept) or None


# --------------------------------------------------------------------------------------------- replay valuation

def replay_history(result: dict, voter: str, keep) -> list[dict]:
    """The voter's final-vote context with every other agent's message filtered by `keep(message index, packet)`.
    Prompts are re-rendered from the messages each call saw (recorded by the discussion), so a filtered message
    changes exactly where it appeared, and a message with nothing left disappears as an undelivered one does."""
    names = set(result["names"])
    texts = {}
    for i, m in enumerate(result["messages"]):
        text = m["text"]
        if m["speaker"] in names and m["speaker"] != voter:
            packets = packetize(text)
            kept = [p for k, p in enumerate(packets) if keep(i, k)]
            text = text if len(kept) == len(packets) else " ".join(kept)
        texts[(m["speaker"], m["round"])] = text

    def shown(refs):
        return [(n, texts[(n, r)]) for n, r in refs if texts[(n, r)]]

    user, contract = template("hiddenbench/user_prompt.txt"), template("baselines/bandmas_contract.txt")
    calls = result["calls"][voter]
    turns = {}  # tag -> the last sample of that turn, the one kept in the history
    for c in calls:
        if c["tag"].startswith("r"):
            turns[c["tag"]] = c
    history = [{"role": "system", "content": result["systems"][voter]}]
    for c in turns.values():
        visible = shown(c["visible"])
        if c["tag"] == "r0":  # keep the initial-vote prefix, re-render the rest as the discussion would
            head = c["prompt"].split("Previous messages from other people:")[0].split("You are the first to speak.")[0]
            prompt = head + (template("hiddenbench/first_user_prompt.txt") if not visible else
                             fill(user, messages=messages_text(visible), extra=""))
        else:
            prompt = fill(user, messages=messages_text(visible) or "(none)", extra="")
        history += [{"role": "user", "content": with_turn(prompt, contract)}, {"role": "assistant", "content": c["text"]}]
    final = next(c for c in reversed(calls) if c["tag"].startswith("vote") and c["tag"] != "vote0")
    group = messages_text(shown(final["visible"])) or "(none)"
    return history + [{"role": "user", "content": fill(template("hiddenbench/vote.txt"), group_discussion=group,
                                                        possible_answers=", ".join(result["options"]))}]


def replay_labels(result: dict, model, *, key: str, max_packets: int, seed: int, usage: dict | None = None) -> list[dict]:
    names = result["names"]
    packets = [(idx, k, p) for idx, m in enumerate(result["messages"]) if m["speaker"] in names
               for k, p in enumerate(packetize(m["text"]))]
    chosen = random.Random(seed).sample(packets, min(max_packets, len(packets)))

    def utility(tag: str, keep) -> float:
        votes = []
        for voter in names:
            history = replay_history(result, voter, keep)
            for attempt in range(3):  # as Agent.vote: retry a reply that names no option
                c = model.chat(history, key=f"{key}|replay|{tag}|{voter}" + (f"|retry{attempt}" if attempt else ""))
                if usage is not None:
                    for k in ("input_tokens", "output_tokens", "reasoning_tokens"):
                        usage[k] = usage.get(k, 0) + getattr(c, k)
                vote = parse_vote(c.text, result["options"])[0]
                if vote is not None:
                    break
            votes.append(vote)
        return sum(v == result["answer"] for v in votes) / len(votes)

    full, empty = utility("all", lambda i, k: True), utility("none", lambda i, k: False)
    rows = []
    for idx, k, packet in chosen:
        minus = utility(f"minus{idx}.{k}", lambda i, j, idx=idx, k=k: (i, j) != (idx, k))
        alone = utility(f"alone{idx}.{k}", lambda i, j, idx=idx, k=k: (i, j) == (idx, k))
        m = result["messages"][idx]
        rows.append({"message": idx, "packet": k, "text": packet, "value": 0.5 * ((full - minus) + (alone - empty)),
                     "features": features(packet, names.index(m["speaker"]), m["round"]),
                     "utilities": {"all": full, "none": empty, "minus": minus, "alone": alone}})
    return rows

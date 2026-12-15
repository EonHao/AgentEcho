"""Content coding of discussion transcripts, as in human hidden-profile studies: for every message, which of the
speaker's own facts it conveys. Generated messages are coded by an LLM coder; a seeded share of them is coded a second
time with the facts listed in reverse order, for the agreement check. Scripted disclosures (Reveal-All,
Reveal-Missing) are coded exactly by text."""
from __future__ import annotations

import csv
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..config import ROOT
from ..harness.prompts import fill, template
from ..runner.store import Store
from ..tasks import load_tasks
from ..tasks.schema import Unit

CODES = ROOT / "results" / "coding"
_LIST = re.compile(r"\[[\d\s,]*\]")


def _parse(text: str, n: int) -> list[int] | None:
    m = _LIST.search(text or "")
    if not m:
        return None
    try:
        return sorted({x - 1 for x in json.loads(m.group(0)) if isinstance(x, int) and 1 <= x <= n})
    except json.JSONDecodeError:
        return None


def _messages(row: dict, units: dict):
    """(index, speaker, text, the speaker's units as worded in the session, scripted) for every agent message."""
    texts = row.get("holding_texts") or [[units[u].text for u in h] for h in row["holdings"]]
    holdings = {name: [Unit(u, t, units[u].shared) for u, t in zip(ids, txt)]
                for name, ids, txt in zip(row["names"], row["holdings"], texts)}
    scripted = {(int(c["tag"][1:]), name) for name, calls in row["calls"].items() for c in calls
                if c.get("scripted") and c["tag"].startswith("r")}
    for i, m in enumerate(row["messages"]):
        if m["speaker"] in holdings:
            yield i, m["speaker"], m["text"], holdings[m["speaker"]], (m["round"], m["speaker"]) in scripted


def codes_path(experiment: str, model: str, coder: str) -> Path:
    return CODES / experiment / coder / f"{model}.jsonl"


def code_experiment(experiment: str, model: str, coder, *, methods=None, reliability: float = 0.1,
                    workers: int = 16) -> int:
    """Codes every agent message of the stored sessions (optionally only `methods`); resumable."""
    units = {u.id: u for t in load_tasks() for u in t.shared + t.hidden}
    store = Store(codes_path(experiment, model, coder.name), siblings=False)  # one file per coded model
    done = store.done()
    jobs = []
    for f in sorted((ROOT / "results" / experiment / model).glob("shard*of*.jsonl")):
        if "manifest" in f.name:
            continue
        for line in f.open():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line still being written (a copy of a running experiment)
            if methods and row["method"] not in methods:
                continue
            for i, speaker, text, held, scripted in _messages(row, units):
                orders = ["fwd"] + (["rev"] if not scripted and
                                    random.Random(f"rel|{row['key']}|{i}").random() < reliability else [])
                for order in orders:
                    key = f"{row['key']}|m{i}|{order}"
                    if key not in done:
                        jobs.append((key, row, i, speaker, text, held[::-1] if order == "rev" else held, order,
                                     scripted))

    def one(job):
        key, row, i, speaker, text, held, order, scripted = job
        if scripted:
            conveyed, raw = [u.id for u in held if u.text in text], None
        else:
            listed = "".join(f"{k + 1}. {u.text}\n" for k, u in enumerate(held))
            prompt = [{"role": "user", "content": fill(template("coding/mentions.txt"), message=text, facts=listed)}]
            for attempt in range(3):
                c = coder.chat(prompt, key=f"code|{key}" + (f"|retry{attempt}" if attempt else ""))
                got, raw = _parse(c.text, len(held)), c.text[-300:]
                if got is not None:
                    break
            if got is None:  # not stored, so a later run retries it; the session stays incomplete meanwhile
                print(f"[coding] unparsed after 3 attempts: {key}", flush=True)
                return
            conveyed = [held[k].id for k in got]
        store.append({"key": key, "session": row["key"], "method": row["method"], "message": i, "speaker": speaker,
                      "order": order, "units": [u.id for u in held], "conveyed": conveyed, "scripted": scripted,
                      "raw": raw})

    def safe(job):  # a message whose call keeps failing (e.g. a gateway outage) is skipped and coded by a later run
        try:
            one(job)
            return True
        except Exception as e:
            print(f"[coding] failed: {job[0]}: {type(e).__name__}: {str(e)[:160]}", flush=True)
            return False

    with ThreadPoolExecutor(workers) as ex:
        failed = sum(not ok for ok in ex.map(safe, jobs))
    if failed:
        print(f"[coding] {failed} of {len(jobs)} messages failed; rerun to code them", flush=True)
    return len(jobs) - failed


def load_codes(experiment: str, model: str, coder: str) -> dict[tuple[str, int], set[str]]:
    """(session key, message index) -> units conveyed, from the forward coding."""
    out = {}
    for line in codes_path(experiment, model, coder).open():
        r = json.loads(line)
        if r["order"] == "fwd" and r["conveyed"] is not None:
            out[(r["session"], r["message"])] = set(r["conveyed"])
    return out


def _kappa(pairs: list[tuple[bool, bool]]) -> tuple[int, float, float]:
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    p1, p2 = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    return n, po, (po - pe) / (1 - pe) if pe < 1 else 1.0


def reliability(experiment: str, model: str, coder: str) -> tuple[int, float, float] | None:
    """(message, fact) pairs coded twice, raw agreement, Cohen's kappa."""
    fwd, rev = {}, {}
    for line in codes_path(experiment, model, coder).open():
        r = json.loads(line)
        if r["conveyed"] is not None and not r["scripted"]:
            (fwd if r["order"] == "fwd" else rev)[(r["session"], r["message"])] = (r["units"], set(r["conveyed"]))
    pairs = [(u in fwd[k][1], u in conv) for k, (units, conv) in rev.items() if k in fwd for u in units]
    return _kappa(pairs) if pairs else None


def export_human_sample(experiment: str, model: str, coder: str, path: Path, n: int = 200, seed: int = 0) -> None:
    """A CSV of `n` coded messages for human coders: one row per (message, fact), with an empty `conveyed` column."""
    units = {u.id: u for t in load_tasks() for u in t.shared + t.hidden}
    rows = [json.loads(line) for line in codes_path(experiment, model, coder).open()]
    rows = [r for r in rows if r["order"] == "fwd" and not r["scripted"] and r["conveyed"] is not None]
    texts = {}
    for f in (ROOT / "results" / experiment / model).glob("*.jsonl"):
        for line in f.open():
            s = json.loads(line)
            texts |= {(s["key"], i): m["text"] for i, m in enumerate(s["messages"])}
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "session", "message_index", "message", "fact_number", "fact_id", "fact", "conveyed"])
        for k, r in enumerate(random.Random(seed).sample(rows, min(n, len(rows)))):
            for j, u in enumerate(r["units"]):
                w.writerow([k, r["session"], r["message"], texts[(r["session"], r["message"])], j + 1, u,
                            units[u].text, ""])


def human_agreement(path: Path, experiment: str, model: str, coder: str) -> tuple[int, float, float]:
    """Agreement and kappa between a filled CSV (conveyed = 1/0) and the LLM coder."""
    llm = load_codes(experiment, model, coder)
    pairs = []
    with path.open() as fh:
        for r in csv.DictReader(fh):
            if r["conveyed"].strip() in ("0", "1"):
                pairs.append((r["fact_id"] in llm[(r["session"], int(r["message_index"]))],
                              r["conveyed"].strip() == "1"))
    return _kappa(pairs)

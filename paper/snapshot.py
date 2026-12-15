"""Compact per-session snapshot of stored results: one JSON line per session with the metrics the tables and figures
read, and nothing from the transcripts. Standard library only, so it runs wherever results/ lives:

    python paper/snapshot.py [--max-mbps 4] EXPERIMENT:MODEL [...] > sessions.jsonl
    python paper/snapshot.py --paper > paper/data/sessions.jsonl      # every run of the paper that exists here

Reads results/<experiment>/<model>/shard*of*.jsonl relative to the working directory (the repository root). A session
stored twice counts once (the last stored row of its key). --max-mbps caps the read rate on shared machines."""
import argparse
import json
import sys
import time
from pathlib import Path

PAPER = {  # experiment -> models, as reported in the paper
    "main": ["ministral3_3b", "gemma4_e4b", "gpt6_luna", "qwen36_plus"],
    "references": ["ministral3_3b", "gemma4_e4b", "gpt6_luna", "qwen36_plus"],
    "ablations": ["ministral3_3b", "gemma4_e4b", "gpt6_luna", "qwen36_plus"],
    "rounds": ["ministral3_3b", "gemma4_e4b", "gpt6_luna", "qwen36_plus"],
    "scaling": ["gemma4_e4b"],
    "scaling_consilience": ["gemma4_e4b"],
    "reveal_unique": ["gemma4_e4b"],
    "reworded": ["ministral3_3b", "gemma4_e4b"],
    "confederates": ["ministral3_3b", "gemma4_e4b"],
    "relay_dose": ["ministral3_3b", "gemma4_e4b"],
    "relay_dose_kv": ["ministral3_3b", "gemma4_e4b"],
    "orchestrator_worker": ["ministral3_3b", "gemma4_e4b"],
    "orchestrator_worker_kv": ["ministral3_3b", "gemma4_e4b"],
    "bcp_main": ["ministral3_3b", "gemma4_e4b"],
    "bcp_references": ["ministral3_3b", "gemma4_e4b"],
    "bcp_reworded": ["ministral3_3b", "gemma4_e4b"],
}
SPEC = ("name", "n", "k", "m", "ratio", "backchannel", "random_keep", "e", "variant", "channel", "form")


def compact(exp: str, model: str, r: dict) -> dict:
    votes = r.get("votes") or []
    acc = r["accuracy"] if "accuracy" in r else (sum(v == r["answer"] for v in votes) / len(votes) if votes else None)
    ck = r.get("ck_share")
    if ck is None and r.get("ck_option") and votes:
        ck = sum(v == r["ck_option"] for v in votes) / len(votes)
    t = r.get("tokens") or {}
    spec = r.get("method_spec") or {}
    spec = spec if isinstance(spec, dict) else {"name": spec}
    return {"exp": exp, "model": model, "key": r["key"], "task": r["task_id"], "session": r["session"],
            "method": r["method"], "spec": {k: spec[k] for k in SPEC if k in spec},
            "harness": r.get("harness"), "n": r.get("n_agents"), "k": r.get("k"), "rounds": r.get("rounds"),
            "e": r.get("e"), "variant": r.get("variant"), "acc": acc, "ck": ck, "maj": r.get("majority_correct"),
            "tok": t.get("input_tokens", 0) + t.get("output_tokens", 0), "bytes": r.get("bytes") or {},
            "truncated": bool(r.get("truncated")), "parse_failures": r.get("parse_failures", 0),
            "code_hash": r.get("code_hash"), "config_hash": r.get("config_hash")}


def rows(exp: str, model: str, rate: float | None):
    out = {}
    for f in sorted(Path("results", exp, model).glob("shard*of*.jsonl")):
        if f.name.endswith(".manifests.jsonl"):
            continue
        t0, nb = time.monotonic(), 0
        with f.open("rb") as fh:
            for line in fh:
                nb += len(line)
                if rate and nb > rate * (time.monotonic() - t0) + 1e6:
                    time.sleep(nb / rate - (time.monotonic() - t0))
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # a line still being written
                    continue
                out[r["key"]] = compact(exp, model, r)
    return out.values()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="EXPERIMENT:MODEL")
    ap.add_argument("--paper", action="store_true", help="every run of the paper found under results/")
    ap.add_argument("--max-mbps", type=float)
    a = ap.parse_args()
    runs = [r.split(":") for r in a.runs] + [[e, m] for e, ms in PAPER.items() for m in ms if a.paper]
    for exp, model in runs:
        n = 0
        for row in rows(exp, model, a.max_mbps * 1e6 if a.max_mbps else None):
            sys.stdout.write(json.dumps(row) + "\n")
            n += 1
        print(f"{exp}:{model} {n} sessions", file=sys.stderr)

"""python scripts/coding/extract_ow_summaries.py [--models ministral3_3b gemma4_e4b] [--n 2 3 5 17]

The blind 45-word-summary sessions of the orchestrator-worker run (results/orchestrator_worker/<model>/), reshaped for
the message coder (echo.coding.mentions: one holding per agent, the decider first), written to
results/ow_summary_coding/<model>/shard0of1.jsonl. Then:
    python scripts/coding/code_messages.py ow_summary_coding --model <model> --reliability 0.1
    python scripts/coding/ow_reach.py        # Appendix A.8: hidden facts that reach the decider
    python scripts/coding/ow_sampling.py     # Appendix A.9: information sampling in the summaries"""
import argparse
import json

from echo.config import ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["ministral3_3b", "gemma4_e4b"])
ap.add_argument("--n", nargs="+", type=int, default=[2, 3, 5, 17])
a = ap.parse_args()

for model in a.models:
    out = {}
    for f in sorted((ROOT / "results" / "orchestrator_worker" / model).glob("shard*of*.jsonl")):
        if f.name.endswith(".manifests.jsonl"):
            continue
        for line in f.open():
            if '"summary_k' not in line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # a line still being written
                continue
            if (r["method_spec"]["name"] != "summary" or r["backchannel"] or r.get("random_keep")
                    or r["n_agents"] not in a.n):
                continue
            out[r["key"]] = {  # the last stored row of a key wins
                "key": r["key"], "task_id": r["task_id"], "session": r["session"], "method": r["method"],
                "n_agents": r["n_agents"], "k": r["k"], "accuracy": r["accuracy"], "names": r["names"],
                "holdings": [r["decider_units"]] + r["worker_units"], "calls": {},
                "messages": [{"speaker": m["speaker"], "round": 1, "text": m["text"]} for m in r["messages"]]}
    dst = ROOT / "results" / "ow_summary_coding" / model / "shard0of1.jsonl"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("".join(json.dumps(v) + "\n" for v in out.values()))
    print(f"{model}: {len(out)} sessions -> {dst.relative_to(ROOT)}")

"""Appendix A.8: share of the decider's missing hidden facts that reach it in the blind 45-word summaries of the
orchestrator-worker run (scripts/coding/extract_ow_summaries.py, then scripts/coding/code_messages.py
ow_summary_coding). A hidden fact reaches the decider when at least one worker's summary conveys it (the discussion
rate pD_h of the sampling analysis). Mean over sessions, by model and N, with the accuracy of the same sessions and
the number of shared-fact mentions per decision.
    python scripts/coding/ow_reach.py"""
import json
import statistics as st
from collections import defaultdict

from echo.coding import load_codes
from echo.config import ROOT
from echo.tasks import load_tasks

UNITS = {u.id: u for t in load_tasks() for u in t.shared + t.hidden}
for model in ("ministral3_3b", "gemma4_e4b"):
    codes = load_codes("ow_summary_coding", model, "gpt6_luna")
    reach, acc, shared_mentions, missing = defaultdict(list), defaultdict(list), defaultdict(list), 0
    for line in (ROOT / "results" / "ow_summary_coding" / model / "shard0of1.jsonl").open():
        r = json.loads(line)
        if any((r["key"], i) not in codes for i in range(len(r["messages"]))):
            missing += 1
            continue
        lacked = {u for h in r["holdings"][1:] for u in h if not UNITS[u].shared} - set(r["holdings"][0])
        said = set().union(*(codes[(r["key"], i)] for i in range(len(r["messages"]))))
        n = r["n_agents"]
        if lacked:
            reach[n].append(len(lacked & said) / len(lacked))
        acc[n].append(r["accuracy"])
        shared_mentions[n].append(sum(UNITS[u].shared for i in range(len(r["messages"])) for u in codes[(r["key"], i)]))
    print(f"{model}: sessions not fully coded {missing}")
    for n in sorted(acc):
        print(f"  N={n:2d}  reach {100 * st.mean(reach[n]):5.1f}%  accuracy {100 * st.mean(acc[n]):5.1f}%"
              f"  shared-fact mentions per decision {st.mean(shared_mentions[n]):5.1f}  sessions {len(acc[n])}")

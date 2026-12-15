"""Information sampling in the blind 45-word summaries of the orchestrator-worker run (Appendix A.9), from the coded
summaries (scripts/coding/extract_ow_summaries.py, then scripts/coding/code_messages.py ow_summary_coding). The senders
are the workers, the receiver is the decider. Shared: units every worker holds (the decider holds them too); hidden: units the decider
lacks, each held by k workers. Per (model, N), pooled over k and sessions:
  pM_s, pM_h   share of a worker's own shared / hidden units its summary conveys
  advantage    discussion rate (conveyed by at least one worker) of shared minus hidden units, observed and as
               predicted when every worker conveys every unit it holds with the pooled rate p: 1 - (1 - p)^holders
  echo         share of conveyed units the decider already held or an earlier worker had already conveyed
  kappa        agreement of the forward and reverse-order codings
    python scripts/coding/ow_sampling.py"""
import json
from collections import defaultdict

import numpy as np

from echo.coding import load_codes, reliability
from echo.config import ROOT
from echo.tasks import load_tasks

UNITS = {u.id: u for t in load_tasks() for u in t.shared + t.hidden}
for model in ("ministral3_3b", "gemma4_e4b"):
    codes = load_codes("ow_summary_coding", model, "gpt6_luna")
    cells = defaultdict(list)
    for line in (ROOT / "results" / "ow_summary_coding" / model / "shard0of1.jsonl").open():
        r = json.loads(line)
        if any((r["key"], i) not in codes for i in range(len(r["messages"]))):
            continue
        decider, workers = set(r["holdings"][0]), [set(h) for h in r["holdings"][1:]]
        holders = defaultdict(int)
        for h in workers:
            for u in h:
                holders[u] += 1
        shared = {u for u in holders if UNITS[u].shared}
        hidden = {u for u in holders if not UNITS[u].shared} - decider
        said = {r["names"].index(m["speaker"]) - 1: codes[(r["key"], i)] for i, m in enumerate(r["messages"])}
        pairs = [(u in shared, u in said.get(w, set())) for w, h in enumerate(workers) for u in h if u in shared | hidden]
        received, deliveries, echoes = set(decider), 0, 0
        for i in range(len(r["messages"])):
            for u in codes[(r["key"], i)]:
                deliveries += 1
                echoes += u in received
                received.add(u)
        mentioned = set().union(*said.values()) if said else set()
        cells[r["n_agents"]].append({
            "pM_s": np.mean([x for s, x in pairs if s]), "pM_h": np.mean([x for s, x in pairs if not s]) if hidden else np.nan,
            "p": np.mean([x for _, x in pairs]), "pD_s": np.mean([u in mentioned for u in shared]),
            "pD_h": np.mean([u in mentioned for u in hidden]) if hidden else np.nan,
            "hs": [holders[u] for u in shared], "hh": [holders[u] for u in hidden], "del": deliveries, "echo": echoes})
    print(f"{model}: kappa (pairs, agreement, kappa) {reliability('ow_summary_coding', model, 'gpt6_luna')}")
    for n, ss in sorted(cells.items()):
        p = np.mean([s["p"] for s in ss])
        exp = np.mean([1 - (1 - p) ** c for s in ss for c in s["hs"]]) - np.mean([1 - (1 - p) ** c for s in ss for c in s["hh"]])
        obs = np.nanmean([s["pD_s"] for s in ss]) - np.nanmean([s["pD_h"] for s in ss])
        print(f"  N={n:2d} sessions {len(ss)}  pM_s {100 * np.mean([s['pM_s'] for s in ss]):5.1f}  pM_h {100 * np.nanmean([s['pM_h'] for s in ss]):5.1f}"
              f"  advantage obs {100 * obs:5.1f} / pred {100 * exp:5.1f} (ratio {obs / exp:.2f})"
              f"  echo {100 * sum(s['echo'] for s in ss) / max(1, sum(s['del'] for s in ss)):5.1f}")

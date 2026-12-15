"""The numbers of the paper that rest on content coding, from the coded transcripts (scripts/coding/), written to
paper/data/coding.json:

  scaling_echo   Figure 3(a): echo share per method and N in the Gemma 4 E4B scaling run (sessions whose every message
                 is coded)
  sampling       Table 8: mention rates and the observed / predicted discussion advantage of shared facts in Default
                 discussions, per N
  reliability    agreement of the forward and reverse-order codings (pairs, raw agreement, Cohen's kappa)
  ow_reach       Appendix A.8: share of the decider's missing hidden facts that reach it in blind summaries
  ow_sampling    Appendix A.9: information sampling in the orchestrator-worker summaries

    python paper/snapshot_coding.py      (needs results/ and results/coding/ of the runs)"""
import json
from collections import defaultdict

import numpy as np

from echo.analysis import load_rows, sampling_table
from echo.analysis.sampling import session_sampling
from echo.coding import load_codes, reliability
from echo.config import ROOT
from echo.tasks import load_tasks

CODER = "gpt6_luna"
UNITS = {u.id: u for t in load_tasks() for u in t.shared + t.hidden}
OUT = ROOT / "paper" / "data" / "coding.json"


def scaling(model: str) -> dict:
    rows, codes = load_rows("scaling", model), load_codes("scaling", model, CODER)
    coded = [r for r in rows if session_sampling(r, codes) is not None]
    tasks = defaultdict(set)
    for r in coded:
        tasks[(r["method"], r["n_agents"])].add(r["task_id"])
    tab = sampling_table(coded, codes)
    echo = {f"{m}|{n}": {"echo": 100 * v["echo_share"], "tasks": len(tasks[(m, n)]), "sessions": v["sessions"]}
            for (m, n), v in tab.items()}
    samp = {str(n): {k: float(v[k]) for k in ("pM_s", "pM_h", "gap_observed", "gap_predicted", "ratio", "echo_share",
                                               "hidden_coverage")} | {"sessions": v["sessions"]}
            for (m, n), v in tab.items() if m == "default"}
    return {"echo": echo, "sampling": samp, "reliability": reliability("scaling", model, CODER)}


def ow_sessions(model: str):
    codes = load_codes("ow_summary_coding", model, CODER)
    for line in (ROOT / "results" / "ow_summary_coding" / model / "shard0of1.jsonl").open():
        r = json.loads(line)
        if all((r["key"], i) in codes for i in range(len(r["messages"]))):
            yield r, [codes[(r["key"], i)] for i in range(len(r["messages"]))]


def ow(model: str) -> tuple[dict, dict]:
    """Reach (A.7) and information sampling (A.8) in the blind summaries, per N; senders are the workers."""
    cells = defaultdict(list)
    for r, said_by_msg in ow_sessions(model):
        decider, workers = set(r["holdings"][0]), [set(h) for h in r["holdings"][1:]]
        holders = defaultdict(int)
        for h in workers:
            for u in h:
                holders[u] += 1
        shared = {u for u in holders if UNITS[u].shared}
        hidden = {u for u in holders if not UNITS[u].shared} - decider
        said = {r["names"].index(m["speaker"]) - 1: c for m, c in zip(r["messages"], said_by_msg)}
        pairs = [(u in shared, u in said.get(w, set())) for w, h in enumerate(workers) for u in h
                 if u in shared | hidden]
        received, deliveries, echoes = set(decider), 0, 0
        for c in said_by_msg:
            for u in c:
                deliveries += 1
                echoes += u in received
                received.add(u)
        mentioned = set().union(*said_by_msg)
        cells[r["n_agents"]].append({
            "acc": r["accuracy"], "reach": len(hidden & mentioned) / len(hidden) if hidden else np.nan,
            "shared_mentions": sum(UNITS[u].shared for c in said_by_msg for u in c),
            "pM_s": np.mean([x for s, x in pairs if s]),
            "pM_h": np.mean([x for s, x in pairs if not s]) if hidden else np.nan, "p": np.mean([x for _, x in pairs]),
            "pD_s": np.mean([u in mentioned for u in shared]),
            "pD_h": np.mean([u in mentioned for u in hidden]) if hidden else np.nan,
            "hs": [holders[u] for u in shared], "hh": [holders[u] for u in hidden], "del": deliveries, "echo": echoes})
    reach, samp = {}, {}
    for n, ss in sorted(cells.items()):
        reach[str(n)] = {"reach": 100 * float(np.nanmean([s["reach"] for s in ss])),
                         "acc": 100 * float(np.mean([s["acc"] for s in ss])),
                         "shared_mentions": float(np.mean([s["shared_mentions"] for s in ss])), "sessions": len(ss)}
        p = np.mean([s["p"] for s in ss])
        pred = (np.mean([1 - (1 - p) ** c for s in ss for c in s["hs"]])
                - np.mean([1 - (1 - p) ** c for s in ss for c in s["hh"]]))
        obs = np.nanmean([s["pD_s"] for s in ss]) - np.nanmean([s["pD_h"] for s in ss])
        samp[str(n)] = {"pM_s": 100 * float(np.mean([s["pM_s"] for s in ss])),
                        "pM_h": 100 * float(np.nanmean([s["pM_h"] for s in ss])),
                        "gap_observed": 100 * float(obs), "gap_predicted": 100 * float(pred),
                        "ratio": float(obs / pred) if abs(pred) > 1e-9 else None,
                        "echo_share": 100 * sum(s["echo"] for s in ss) / max(1, sum(s["del"] for s in ss))}
    return reach, samp


if __name__ == "__main__":
    out = {"scaling": {m: scaling(m) for m in ("gemma4_e4b",)},
           "ow_reach": {}, "ow_sampling": {}, "ow_reliability": {}}
    for m in ("ministral3_3b", "gemma4_e4b"):
        out["ow_reach"][m], out["ow_sampling"][m] = ow(m)
        out["ow_reliability"][m] = reliability("ow_summary_coding", m, CODER)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT.relative_to(ROOT)}")

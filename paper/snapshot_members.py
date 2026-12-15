"""Accuracy of the original members in the scaling run (Section 4.4, Appendix A.4), written to paper/data/members.json.

The scaling run adds agents that hold only the shared facts. To rule out that accuracy falls only because those
agents, who never see a hidden fact unless someone says it, are averaged in, this keeps the members that hold a hidden
fact (the agents of the original HiddenBench task) and reports, per method and N, their accuracy after the discussion
and before it (their private initial vote), averaged over sessions within a task and then over tasks.

    python paper/snapshot_members.py      (needs results/scaling/<model>/)"""
import json
import statistics as st
from collections import defaultdict

from echo.analysis import load_rows
from echo.config import ROOT
from echo.tasks import load_tasks

UNITS = {u.id: u for t in load_tasks() for u in t.shared + t.hidden}
OUT = ROOT / "paper" / "data" / "members.json"


def members(model: str) -> dict:
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in load_rows("scaling", model):
        orig = [i for i, h in enumerate(r["holdings"]) if any(not UNITS[u].shared for u in h)]
        added = [i for i in range(len(r["holdings"])) if i not in orig]
        c = cells[(r["method"], r["n_agents"])]
        final = [v == r["answer"] for v in r["votes"]]
        initial = [v == r["answer"] for v in r["initial_votes"]]
        c["all"][r["task_id"]].append(st.mean(final))
        c["original"][r["task_id"]].append(st.mean(final[i] for i in orig))
        c["original_initial"][r["task_id"]].append(st.mean(initial[i] for i in orig))
        if added:
            c["added"][r["task_id"]].append(st.mean(final[i] for i in added))
    return {f"{m}|{n}": {k: {"mean": 100 * st.mean(st.mean(v) for v in per.values()), "tasks": len(per)}
                         for k, per in c.items()} for (m, n), c in sorted(cells.items())}


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"gemma4_e4b": members("gemma4_e4b")}, indent=1))
    print(f"wrote {OUT.relative_to(ROOT)}")

"""python scripts/data/select_bcp.py --model M [--max-tasks 65]: the BC-HP tasks that are hidden profiles for model M.

Whether a BC-HP task is a hidden profile depends on what the model already knows, so the test is made per model from
its bcp_references run (three sessions per task), with HiddenBench's three conditions:
  full_information  one agent with every excerpt picks the answer (majority of sessions);
  shared_only       one agent with the shared excerpts picks the common-knowledge option (majority of sessions);
  alone             the agents of a session, each deciding from its own excerpts, are correct at most half the time
                    (averaged over sessions).
At most --max-tasks of them (as many as HiddenBench has tasks), in a fixed order that does not depend on the model,
go to data/derived/bcp_hidden_profile/<model>.json, which bcp_main and bcp_reworded read (tasks: hidden_profile)."""
import argparse, glob, hashlib, json
from collections import Counter, defaultdict
from echo.config import ROOT
from echo.tasks import browsecomp as B

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--max-tasks", type=int, default=65)
ap.add_argument("--max-alone", type=float, default=0.5)
a = ap.parse_args()

tasks = {t.id: t for t in B.load_tasks()}
runs = defaultdict(lambda: defaultdict(list))   # task -> method -> session records
for f in glob.glob(str(ROOT / "results" / "bcp_references" / a.model / "shard*of*.jsonl")):
    if f.endswith(".manifests.jsonl"):
        continue
    for line in open(f):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:  # a line being written
            continue
        runs[r["task_id"]][r["method"]].append(r)

missing = [t for t in tasks if any(len(runs[t][m]) < 3 for m in ("full_information", "shared_only", "alone"))]
if missing:
    raise SystemExit(f"bcp_references/{a.model} is incomplete for {len(missing)} of {len(tasks)} tasks; finish it first")

why, keep = Counter(), []
for tid, t in tasks.items():
    m = runs[tid]
    full = sum(r["majority_correct"] for r in m["full_information"]) * 2 > len(m["full_information"])
    shared = sum(r["votes"][0] == t.ck_option for r in m["shared_only"]) * 2 > len(m["shared_only"])
    alone = sum(r["accuracy"] for r in m["alone"]) / len(m["alone"])
    ok = (full, shared, alone <= a.max_alone)
    why[("full_information correct" if full else "full_information wrong",
         "shared_only gives the common-knowledge option" if shared else "shared_only does not",
         f"alone <= {a.max_alone}" if ok[2] else f"alone > {a.max_alone}")] += 1
    if all(ok):
        keep.append(tid)

order = sorted(keep, key=lambda tid: hashlib.sha256(f"bcp-select|{tid}".encode()).hexdigest())
chosen = sorted(order[: a.max_tasks])
B.HIDDEN_PROFILE.mkdir(parents=True, exist_ok=True)
out = B.HIDDEN_PROFILE / f"{a.model}.json"
out.write_text(json.dumps({"model": a.model, "candidates": len(tasks), "hidden_profiles": len(keep),
                           "max_tasks": a.max_tasks, "max_alone": a.max_alone, "tasks": chosen}, indent=1))
print(f"{a.model}: {len(keep)} of {len(tasks)} BC-HP tasks are hidden profiles; {len(chosen)} -> {out}")
for k, v in why.most_common():
    print(f"  {v:4d}  " + "; ".join(k))

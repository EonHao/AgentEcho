"""python scripts/data/build_bcp.py [--model gpt6_luna] [--workers 32] [--limit N]: builds BC-HP (echo/tasks/browsecomp.py).
1. data/derived/bcp_pool.json: excerpts of every candidate question (decrypts BrowseComp-Plus once; no model calls).
2. Per question, the model reads the question and the highest-BM25 negatives and names the answer they point to, with
   the documents that support it: that answer is the common-knowledge option, and the shared units are those documents
   (at most three; a single document is split into its passages, browsecomp.shared_units). A third option is a
   plausible wrong answer of the same kind.
3. Screening with the experiment's own single-agent prompts, under each rotation of the options: all units must give
   the answer (majority of rotations), so the task is solvable from its documents. Whether a task is a hidden profile
   depends on what a model already knows (a strong model often names a BrowseComp answer from the shared units alone),
   so that test is made per model from its reference runs (scripts/data/select_bcp.py). --screen hp applies it here instead,
   with the build model: the shared units alone must give the common-knowledge option and an agent holding the shared
   units and one hidden unit must be correct at most half the time (averaged over agents).
   Every decision is written to data/derived/bcp_build.jsonl; the kept tasks to data/derived/bcp_tasks.json.
Model calls are cached, so a rerun is cheap."""
import argparse, json, random, re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from echo.config import ROOT
from echo.harness.prompts import fill, template
from echo.harness.single import run_single
from echo.llm import load_model
from echo.llm.base import resample
from echo.tasks import browsecomp as B

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="gpt6_luna")
ap.add_argument("--workers", type=int, default=32)
ap.add_argument("--limit", type=int)
ap.add_argument("--max-alone", type=float, default=0.5)
ap.add_argument("--screen", choices=["solvable", "hp"], default="solvable")
a = ap.parse_args()
LOG = ROOT / "data" / "derived" / "bcp_build.jsonl"

if not B.POOL.exists():
    print("decrypting BrowseComp-Plus and selecting passages ...", flush=True)
    B.POOL.parent.mkdir(parents=True, exist_ok=True)
    B.POOL.write_text(json.dumps(B.build_pool(B.load_raw()), ensure_ascii=False))
pool = json.loads(B.POOL.read_text())
qids = sorted(pool, key=lambda q: random.Random(f"bcp-order|{q}").random())[: a.limit]
print(f"{len(pool)} candidate questions; building {len(qids)}", flush=True)
model = load_model(a.model, concurrency=a.workers)


def norm(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())
    return " ".join(w for w in s.split() if w not in ("the", "a", "an"))


def same(x: str, y: str) -> bool:
    x, y = norm(x), norm(y)
    return bool(x) and bool(y) and (x == y or f" {x} " in f" {y} " or f" {y} " in f" {x} ")


def ask_json(prompt: str, key: str) -> dict | None:
    def parse(c):
        m = re.search(r"\{.*\}", c.text or "", re.S)
        try:
            return json.loads(m.group(0), strict=False) if m else None
        except json.JSONDecodeError:
            return None
    tries = resample(model, [{"role": "user", "content": prompt}], key=key, attempts=3, ok=lambda c: parse(c) is not None)
    return parse(tries[-1])


def majority(task, units, label: str) -> tuple[str | None, list]:
    k, votes = len(task.options), []
    for r in range(k):
        us = random.Random(f"bcp-screen|{task.id}|{label}|{r}").sample(units, len(units))
        votes.append(run_single(task, us, task.options[r:] + task.options[:r], model,
                                key=f"bcp-screen|{task.id}|{label}|rot{r}")["vote"])
    c = Counter(v for v in votes if v)
    best = max(c, key=lambda o: (c[o], -task.options.index(o))) if c else None
    return (best if best and c[best] * 2 > k else None), votes


def one(qid: str) -> dict:
    e = pool[qid]
    docs = "".join(f"[{i + 1}] {n['text']}\n\n" for i, n in enumerate(e["negatives"]))
    p = ask_json(fill(template("bcp/propose_ck.txt"), question=e["question"], documents=docs), f"bcp-ck|{qid}")
    out = {"qid": qid}
    if not p or not isinstance(p.get("answer"), str) or not p["answer"].strip():
        return {**out, "kept": False, "reason": "no common-knowledge answer"}
    ck = " ".join(p["answer"].split())
    if same(ck, e["answer"]):
        return {**out, "kept": False, "reason": "negatives point to the answer", "ck": ck}
    nums = [i for i in dict.fromkeys(p.get("documents") or []) if isinstance(i, int) and 1 <= i <= len(e["negatives"])]
    if not nums:
        return {**out, "kept": False, "reason": "no supporting negative", "ck": ck, "n_cited": 0}
    shared = B.shared_units([e["negatives"][i - 1]["text"] for i in nums])
    d = ask_json(fill(template("bcp/distractor.txt"), question=e["question"], answer=e["answer"], other=ck),
                 f"bcp-distractor|{qid}")
    third = " ".join((d or {}).get("answer", "").split()) if isinstance((d or {}).get("answer"), str) else ""
    if not third or same(third, e["answer"]) or same(third, ck):
        return {**out, "kept": False, "reason": "no distinct distractor", "ck": ck}
    task = B.make_task(qid, e, shared, [e["answer"], ck, third], ck)
    full_vote, fv = majority(task, list(task.shared + task.hidden), "full")
    if a.screen == "solvable":
        kept = full_vote == task.answer
        return {**out, "kept": kept, "reason": "kept" if kept else "all units do not give the answer", "ck": ck,
                "distractor": third, "n_cited": len(nums), "n_shared": len(task.shared), "n_hidden": len(task.hidden),
                "full_votes": fv, "task": B.task_to_json(task) if kept else None}
    shared_vote, sv = majority(task, list(task.shared), "shared")
    alone = []
    for j, h in enumerate(task.hidden):
        us = random.Random(f"bcp-alone|{task.id}|{j}").sample(list(task.shared) + [h], len(task.shared) + 1)
        r = j % len(task.options)
        alone.append(run_single(task, us, task.options[r:] + task.options[:r], model,
                                key=f"bcp-screen|{task.id}|alone{j}")["vote"] == task.answer)
    stats = {"ck": ck, "distractor": third, "n_cited": len(nums), "n_shared": len(task.shared), "n_hidden": len(task.hidden),
             "shared_vote_ok": shared_vote == ck, "full_vote_ok": full_vote == task.answer,
             "alone_acc": sum(alone) / len(alone), "shared_votes": sv, "full_votes": fv}
    kept = stats["shared_vote_ok"] and stats["full_vote_ok"] and stats["alone_acc"] <= a.max_alone
    reason = "kept" if kept else ("shared units do not give the common-knowledge option" if not stats["shared_vote_ok"]
                                  else "all units do not give the answer" if not stats["full_vote_ok"]
                                  else "agents alone too accurate")
    return {**out, "kept": kept, "reason": reason, **stats, "task": B.task_to_json(task) if kept else None}


def safe(qid: str) -> dict:  # a question whose calls keep failing is reported, not kept; a rerun retries it (cached)
    try:
        return one(qid)
    except Exception as e:
        return {"qid": qid, "kept": False, "reason": "error", "error": f"{type(e).__name__}: {str(e)[:200]}"}


with ThreadPoolExecutor(max(1, a.workers // 4)) as ex, LOG.open("w") as log:
    rows = []
    for i, r in enumerate(ex.map(safe, qids), 1):
        rows.append(r)
        log.write(json.dumps({k: v for k, v in r.items() if k != "task"}, ensure_ascii=False) + "\n"); log.flush()
        if i % 50 == 0:
            print(f"{i}/{len(qids)}: kept {sum(x['kept'] for x in rows)}", flush=True)
kept = [r["task"] for r in rows if r["kept"]]
B.TASKS.write_text(json.dumps({"source": "BrowseComp-Plus (decrypted; never publish)", "model": a.model,
                               "screen": a.screen, "max_alone": a.max_alone, "tasks": kept}, ensure_ascii=False, indent=1))
print(f"kept {len(kept)} of {len(rows)} -> {B.TASKS}")
print(Counter(r["reason"] for r in rows).most_common())

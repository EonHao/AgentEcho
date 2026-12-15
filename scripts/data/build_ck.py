"""python scripts/data/build_ck.py [--model gpt6_luna]: the common-knowledge option of every task, written to
data/derived/ck_options.json. One agent holding only the shared facts (in a fixed shuffled order) votes once under
each cyclic rotation of the options, so every option appears in every position; the option with the most votes wins,
ties going to the earlier option in the benchmark's order. Reports the agreement across rotations, the tasks without
any valid vote, and the tasks whose common-knowledge option is the correct answer (expected: none)."""
import argparse, json, random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from echo.harness.single import run_single
from echo.llm import load_model
from echo.tasks import load_tasks
from echo.tasks.hiddenbench import CK_OPTIONS

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="gpt6_luna")
ap.add_argument("--workers", type=int, default=16)
a = ap.parse_args()
model, tasks = load_model(a.model), load_tasks()


def one(task):
    facts = random.Random(f"ck|{task.id}").sample(task.shared, len(task.shared))
    k = len(task.options)
    votes = [run_single(task, facts, task.options[r:] + task.options[:r], model, key=f"ck|{task.id}|rot{r}")["vote"]
             for r in range(k)]
    counts = Counter(v for v in votes if v)
    if not counts:
        return task.id, None, 0.0
    best = max(counts, key=lambda o: (counts[o], -task.options.index(o)))
    return task.id, best, counts[best] / k


with ThreadPoolExecutor(a.workers) as ex:
    out = list(ex.map(one, tasks))
ck = {tid: o for tid, o, _ in out if o is not None}
CK_OPTIONS.parent.mkdir(parents=True, exist_ok=True)
CK_OPTIONS.write_text(json.dumps(ck, indent=1, ensure_ascii=False))
answers = {t.id: t.answer for t in tasks}
agree = [x for _, o, x in out if o is not None]
print(f"{len(ck)}/{len(tasks)} tasks, agreement across rotations {100 * sum(agree) / len(agree):.1f}%")
print("no valid vote:", [tid for tid, o, _ in out if o is None])
print("common-knowledge option equals the answer:", [t for t in ck if ck[t] == answers[t]])

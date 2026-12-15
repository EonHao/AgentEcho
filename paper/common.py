"""Shared helpers of the paper scripts: the per-session snapshot (paper/data/sessions.jsonl.gz, from paper/snapshot.py)
and the averaging used throughout the paper. Accuracy and common-knowledge share are averaged over the sessions of a
task, then over tasks; tokens and bytes are averaged over sessions. Paired comparisons over tasks use a task bootstrap
(10,000 resamples, seed 0) and a Wilcoxon signed-rank test."""
import gzip
import json
import random
import statistics as st
from collections import defaultdict
from functools import cache
from pathlib import Path

from scipy.stats import binomtest, wilcoxon

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "out"
NAMES = {"ministral3_3b": "Ministral 3 3B", "gemma4_e4b": "Gemma 4 E4B", "gpt6_luna": "GPT-6 Luna",
         "qwen36_plus": "Qwen3.6-Plus"}


@cache
def sessions() -> tuple[dict, ...]:
    with gzip.open(DATA / "sessions.jsonl.gz", "rt") as fh:
        return tuple(json.loads(line) for line in fh)


def select(exp: str, model: str, **where) -> list[dict]:
    """Sessions of one run whose fields (or method_spec fields, prefixed `spec_`) equal the given values."""
    out = []
    for r in sessions():
        if r["exp"] != exp or r["model"] != model:
            continue
        if all((r["spec"].get(k[5:]) if k.startswith("spec_") else r.get(k)) == v for k, v in where.items()):
            out.append(r)
    return out


def per_task(rows: list[dict], metric: str = "acc") -> dict[str, float]:
    t = defaultdict(list)
    for r in rows:
        if r[metric] is not None:
            t[r["task"]].append(float(r[metric]))
    return {k: st.mean(v) for k, v in t.items()}


def task_mean(rows: list[dict], metric: str = "acc", tasks=None) -> float:
    """Mean over tasks (in %) of the per-task mean over sessions."""
    pt = per_task(rows, metric)
    xs = [v for k, v in pt.items() if tasks is None or k in tasks]
    return 100 * st.mean(xs) if xs else float("nan")


def tokens(rows: list[dict]) -> float:
    """Tokens per decision, thousands."""
    return st.mean(r["tok"] for r in rows) / 1000


def total_bytes(r: dict) -> int:
    return sum(r["bytes"].values())


def bootstrap_ci(d: list[float], n: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    boots = sorted(st.mean(rng.choice(d) for _ in d) for _ in range(n))
    return boots[int(0.025 * n) - 1], boots[int(0.975 * n) - 1]


def paired(a: dict[str, float], b: dict[str, float]) -> dict:
    """a - b over common tasks, in points: mean, bootstrap 95% CI, Wilcoxon p, tasks better/worse."""
    ts = sorted(set(a) & set(b))
    d = [100 * (a[t] - b[t]) for t in ts]
    lo, hi = bootstrap_ci(d)
    return {"diff": st.mean(d), "ci": (lo, hi), "p": wilcoxon(d).pvalue if any(d) else 1.0, "tasks": len(ts),
            "better": sum(x > 0 for x in d), "worse": sum(x < 0 for x in d)}


def mcnemar(a: dict, b: dict) -> dict:
    """Sessions paired by key: exact McNemar (binomial) test on discordant pairs, b better than a counted as up."""
    common = [s for s in a if s in b]
    up = sum(a[s] < b[s] for s in common)
    down = sum(a[s] > b[s] for s in common)
    return {"pairs": len(common), "up": up, "down": down, "p": binomtest(up, up + down, 0.5).pvalue if up + down else 1.0}


def rank_marks(values: dict, higher: bool, fmt: str = "{:.1f}") -> dict:
    """Best (bold) and second best (underline), compared as printed so printed ties share a place."""
    shown = {k: float(fmt.format(v)) for k, v in values.items()}
    levels = sorted(set(shown.values()), reverse=higher)
    return {k: "best" if x == levels[0] else "second" if len(levels) > 1 and x == levels[1] else None
            for k, x in shown.items()}


def mark(text: str, place) -> str:
    return r"\textbf{" + text + "}" if place == "best" else r"\underline{" + text + "}" if place == "second" else text


def signed(x: float, fmt: str = "{:.1f}") -> str:
    return ("+" if x >= 0 else "$-$") + fmt.format(abs(x))


def write(name: str, lines: list[str]) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text("\n".join(lines) + "\n")
    print(f"wrote paper/out/{name}")

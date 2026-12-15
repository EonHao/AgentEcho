"""Per-method summaries. Metrics are averaged over sessions within a task, then over tasks; intervals come from a
bootstrap over tasks, and paired comparisons use a Wilcoxon signed-rank test over tasks."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

from ..harness.voting import majority

METRICS = ("accuracy", "ck_share", "majority_correct", "tokens")


def session_metrics(row: dict, ck: dict) -> dict:
    votes, task_ck = row["votes"], ck.get(row["task_id"], row.get("ck_option"))
    winner = row["majority"] if "majority" in row else majority(votes)[0]
    t = row["tokens"]
    return {"accuracy": row["accuracy"],
            "ck_share": None if task_ck is None else sum(v == task_ck for v in votes) / len(votes),
            "majority_correct": float(winner == row["answer"]),
            "tokens": t["input_tokens"] + t["output_tokens"]}


def cell_labels(rows: list[dict]) -> dict[str, str]:
    """Row key -> analysis cell: the method, plus T and N when a method was run with several values."""
    seen = defaultdict(lambda: (set(), set()))
    for r in rows:
        seen[r["method"]][0].add(r.get("rounds"))
        seen[r["method"]][1].add(r.get("n_agents"))
    out = {}
    for r in rows:
        rounds, ns = seen[r["method"]]
        out[r["key"]] = r["method"] + (f" T={r.get('rounds')}" if len(rounds) > 1 else "") + \
            (f" N={r.get('n_agents')}" if len(ns) > 1 else "")
    return out


def by_task(rows: list[dict], ck: dict, metric: str, extra: dict | None = None) -> dict[str, dict[str, float]]:
    """cell -> task -> mean of `metric` over sessions. `extra` maps row keys to per-session metrics computed
    elsewhere (e.g. from content coding)."""
    labels, acc = cell_labels(rows), defaultdict(lambda: defaultdict(list))
    for r in rows:
        v = (extra or {}).get(r["key"], {}).get(metric) if metric not in METRICS else session_metrics(r, ck)[metric]
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            acc[labels[r["key"]]][r["task_id"]].append(v)
    return {m: {t: float(np.mean(v)) for t, v in tasks.items()} for m, tasks in acc.items()}


def bootstrap(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    x = np.asarray(values, float)
    means = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare(a: dict[str, float], b: dict[str, float]) -> dict:
    """Paired over the tasks both methods have: mean of a - b, task-bootstrap 95% CI, Wilcoxon p."""
    tasks = sorted(set(a) & set(b))
    d = [a[t] - b[t] for t in tasks]
    mean, lo, hi = bootstrap(d)
    p = 1.0 if not any(d) else float(wilcoxon(d, zero_method="wilcox").pvalue)
    return {"diff": mean, "lo": lo, "hi": hi, "p": p, "tasks": len(tasks)}


def summarize(rows: list[dict], ck: dict, extra: dict | None = None) -> dict[str, dict]:
    """cell -> {metric: (mean, lo, hi)} plus the number of tasks and sessions. With `extra` (per-session metrics
    from content coding, e.g. echo share and hidden coverage), those metrics are summarized the same way."""
    labels = cell_labels(rows)
    out: dict = {}
    names = list(METRICS) + sorted({k for v in (extra or {}).values() for k in v})
    for metric in names:
        for m, tasks in by_task(rows, ck, metric, extra).items():
            out.setdefault(m, {"tasks": len(tasks), "sessions": sum(labels[r["key"]] == m for r in rows)})
            out[m][metric] = bootstrap(list(tasks.values()))
    return out

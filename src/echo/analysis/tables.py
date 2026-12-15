from __future__ import annotations

from .load import ck_options, load_rows
from .metrics import by_task, compare, summarize

OURS = ("reveal_missing",)


def main_table(models: list[str], experiment: str = "main", methods: list[str] | None = None) -> str:
    """Markdown: accuracy (95% CI) / common-knowledge share / tokens per decision, per method and model. A dagger
    marks our methods when they beat the best baseline (Wilcoxon p < 0.05 and CI above zero)."""
    ck, cols, order = ck_options(), {}, list(methods or [])
    for model in models:
        rows = load_rows(experiment, model)
        if not rows:
            continue
        summ, acc = summarize(rows, ck), by_task(rows, ck, "accuracy")
        order += [m for m in summ if m not in order]
        baselines = [m for m in summ if m not in OURS]
        best = max(baselines, key=lambda m: summ[m]["accuracy"][0]) if baselines else None
        cell = {}
        for m, s in summ.items():
            mark = ""
            if m in OURS and best:
                c = compare(acc[m], acc[best])
                mark = "†" if c["p"] < 0.05 and c["lo"] > 0 else ""
            a, ckv, tok = s["accuracy"], s.get("ck_share"), s["tokens"][0]
            cell[m] = (f"{100 * a[0]:.1f}{mark} [{100 * a[1]:.1f}, {100 * a[2]:.1f}] / "
                       f"{'-' if ckv is None else f'{100 * ckv[0]:.1f}'} / {tok / 1000:.1f}k")
        cols[model] = cell
    head = "| Method | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    return head + "".join(f"| {m} | " + " | ".join(cols[c].get(m, "") for c in cols) + " |\n" for m in order)

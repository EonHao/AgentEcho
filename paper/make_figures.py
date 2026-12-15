"""The results figures of the paper in paper/out/, from paper/data/sessions.jsonl.gz and paper/data/coding.json.

    python paper/make_figures.py      (needs the [paper] extra: matplotlib)

Figure 3 (scaling, Gemma 4 E4B): echo share, accuracy, common-knowledge share and tokens per decision against N. Per
N, accuracy and common-knowledge share are averaged over the tasks every method finished (N = 3 exists only for the
seven three-agent tasks, so the curves start at N = 4); Consilience runs on its own 20-task subset up to N = 9. The
gray band is the task-bootstrap 95% CI of a single agent deciding from its own facts.
Figure 4 (confederates): change in accuracy and common-knowledge share of the real agents against the number of
confederates e, relative to Default in the same run, paired over tasks, with task-bootstrap 95% CIs."""
import json
import statistics as st

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from common import DATA, OUT, bootstrap_ci, paired, per_task, select
from style import BAND, EFF, GRID, INK, MUTED, OURS, PROMPT, RC, STYLE, handle

plt.rcParams.update(RC)


def scaling_data(model: str = "gemma4_e4b") -> dict:
    rows = select("scaling", model) + select("scaling_consilience", model)
    main = ("default", "reveal_all", "bandmas", "tom", "reveal_missing")
    by = {}
    for r in rows:
        by.setdefault((r["method"], r["n"]), []).append(r)
    echo = json.loads((DATA / "coding.json").read_text())["scaling"][model]["echo"]
    out = {}
    for n in sorted({n for _, n in by}):
        common = set.intersection(*(set(per_task(by[(k, n)])) for k in main if (k, n) in by)) \
            if all((k, n) in by for k in main) else set()
        for (k, n2), rs in by.items():
            if n2 != n:
                continue
            tasks = common if k in main else set(per_task(rs))
            if not tasks:
                continue
            row = {"tasks": len(tasks), "acc": 100 * st.mean(v for t, v in per_task(rs).items() if t in tasks),
                   "ck": 100 * st.mean(v for t, v in per_task(rs, "ck").items() if t in tasks),
                   "tok": st.mean(r["tok"] for r in rs if r["task"] in tasks) / 1000}
            if f"{k}|{n}" in echo:
                row["echo"] = echo[f"{k}|{n}"]["echo"]
            out.setdefault(k, {})[n] = row
    alone = select("references", model, method="alone")
    band = {m: bootstrap_ci([100 * v for v in per_task(alone, m).values()]) for m in ("acc", "ck")}
    return {"methods": out, "alone_ci": band}


def figure_scaling(model: str = "gemma4_e4b") -> None:
    D = scaling_data(model)
    order = ["reveal_missing", "reveal_all", "tom", "bandmas", "consilience", "default"]
    ns, min_tasks = [4, 5, 7, 9, 17], {"consilience": 20}

    def series(k, metric):
        pts = [(n, r[metric]) for n in ns if (r := D["methods"].get(k, {}).get(n))
               and r["tasks"] >= min_tasks.get(k, 1) and metric in r]
        return [x for x, _ in pts], [y for _, y in pts]

    def panel(ax, metric, title, ylim=None, log=False, band=False):
        if band:
            ax.axhspan(*D["alone_ci"][metric], color=BAND, lw=0, zorder=0)
        for k in reversed(order):
            xs, ys = series(k, metric)
            if not xs:
                continue
            _, color, marker, size, hollow = STYLE[k]
            ours = k == "reveal_missing"
            ax.plot(xs, ys, color=color, lw=1.6 if ours else 1.0, zorder=4 if ours else 3, solid_capstyle="round")
            ax.scatter(xs, ys, s=size * 0.75, marker=marker, zorder=5 if ours else 3,
                       facecolor="white" if hollow else color, edgecolor=color if hollow else "white",
                       linewidth=0.9 if hollow else 0.5)
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.minorticks_off()
        ax.set_xlim(3.7, 18.5)
        if log:
            ax.set_yscale("log")
            ax.set_yticks([20, 50, 200, 500, 2000])
            ax.set_yticklabels(["20k", "50k", "200k", "500k", "2M"])
            ax.minorticks_off()
        elif ylim:
            ax.set_ylim(*ylim)
            ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(title, fontsize=6.6, color=INK, pad=3, loc="left")

    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(3.03, 3.15))
    panel(a, "echo", "(a) echo share (%)", ylim=(0, 100))
    panel(b, "acc", "(b) accuracy (%)", ylim=(0, 100), band=True)
    panel(c, "ck", "(c) CK vote share (%)", ylim=(0, 100), band=True)
    panel(d, "tok", "(d) tokens per decision", log=True)
    for ax in (c, d):
        ax.set_xlabel("agents $N$", color=MUTED, labelpad=1.5)
    handles = [handle(k) for k in order if series(k, "acc")[0]]
    handles.append(Patch(facecolor=BAND, edgecolor="none", label="One agent, own facts"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=5.8, handletextpad=0.2,
               columnspacing=0.8, labelspacing=0.45, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.1, right=0.985, top=0.95, bottom=0.235, wspace=0.28, hspace=0.42)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "fig3_scaling.pdf")
    print("wrote paper/out/fig3_scaling.pdf")
    m = D["methods"]
    print(f"  Default {m['default'][4]['acc']:.1f} -> {m['default'][17]['acc']:.1f} from N = 4 to 17; back-channel "
          f"{min(r['acc'] for r in m['reveal_missing'].values() if r['tasks'] > 7):.1f}-"
          f"{max(r['acc'] for r in m['reveal_missing'].values() if r['tasks'] > 7):.1f}; at N = 17 tokens "
          f"{m['reveal_missing'][17]['tok']:.0f}k vs Reveal-All {m['reveal_all'][17]['tok']:.0f}k")


def figure_confederates() -> None:
    models = [("gemma4_e4b", "Gemma"), ("ministral3_3b", "Ministral")]
    variants = [("held", PROMPT, "o"), ("new", OURS, "D"), ("filler", EFF, "s")]
    es = [1, 3, 7]
    fig, axes = plt.subplots(2, 2, figsize=(3.03, 2.55), sharex=True)
    for row, (m, name) in enumerate(models):
        for col, metric in enumerate(("acc", "ck")):
            ax = axes[row][col]
            base = per_task(select("confederates", m, method="default"), metric)
            ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
            for i, (v, color, marker) in enumerate(variants):
                pts = [paired(per_task(select("confederates", m, method=f"confederates_count{e}_variant{v}"), metric),
                              base) for e in es]
                xs = [x * (1 + 0.07 * (i - 1)) for x in es]  # dodge
                ys = [p["diff"] for p in pts]
                ax.errorbar(xs, ys, yerr=[[y - p["ci"][0] for y, p in zip(ys, pts)], [p["ci"][1] - y for y, p in zip(ys, pts)]],
                            color=color, lw=1.0, elinewidth=0.6, capsize=0, marker=marker, markersize=3.6,
                            markeredgecolor="white", markeredgewidth=0.4, zorder=3, label=v)
                if metric == "acc" and m == "gemma4_e4b":
                    print(f"  confederates {name} {v}: " + ", ".join(f"e={e} {p['diff']:+.1f} (p={p['p']:.2g})"
                                                                     for e, p in zip(es, pts)))
            ax.set_xscale("log")
            ax.set_xticks(es)
            ax.set_xticklabels([str(e) for e in es])
            ax.minorticks_off()
            ax.set_xlim(0.8, 8.8)
            ax.set_ylim(-35, 40)
            ax.set_yticks([-30, -15, 0, 15, 30])
            ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            what = "accuracy" if metric == "acc" else "CK share"
            ax.set_title(f"({'abcd'[2 * row + col]}) {name}, {what}", fontsize=6.3, color=INK, pad=3, loc="left")
            if row == 1:
                ax.set_xlabel("confederates $e$", fontsize=6.3, color=INK, labelpad=1)
        axes[row][0].set_ylabel("change (points)", fontsize=6.3, color=INK, labelpad=1)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, [f"{l} confederates" for l in labels], loc="upper center", frameon=False, fontsize=6,
               handlelength=1.4, ncol=3, columnspacing=1.0, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.6, rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "fig4_confederates.pdf")
    print("wrote paper/out/fig4_confederates.pdf")


if __name__ == "__main__":
    figure_scaling()
    figure_confederates()

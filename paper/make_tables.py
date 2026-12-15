"""Every data table of the paper as a LaTeX tabular in paper/out/, plus the numbers quoted in the text, from
paper/data/sessions.jsonl.gz (paper/snapshot.py), paper/data/coding.json (paper/snapshot_coding.py) and
paper/data/recorded.json (values whose raw sessions are not part of the release; see paper/README.md).

    python paper/make_tables.py

The macros the tables use (\\grouprow, \\ind, \\chg, \\spill, the Y column, the color oursrow) are in
paper/macros.tex."""
import json
import statistics as st
from collections import defaultdict

from common import (
    DATA,
    NAMES,
    mark,
    mcnemar,
    paired,
    per_task,
    rank_marks,
    select,
    signed,
    task_mean,
    tokens,
    total_bytes,
    write,
)

ALL4 = ["ministral3_3b", "gemma4_e4b", "gpt6_luna", "qwen36_plus"]
OPEN = ["ministral3_3b", "gemma4_e4b"]
CODING = json.loads((DATA / "coding.json").read_text())
RECORDED = json.loads((DATA / "recorded.json").read_text())
MEMBERS = json.loads((DATA / "members.json").read_text())


# Table 1: main results -------------------------------------------------------------------------------------------
GROUPS = [
    (None, [("default", r"Default \citep{li2026hiddenbench}")]),
    ("Efficiency", [("agentprune", r"AgentPrune \citep{zhang2025agentprune}"),
                    ("bandmas", r"BANDMAS \citep{dong2026bandmas}")]),
    ("Prompting and protocol", [("share_all", r"Share All \citep{li2026hiddenbench}"),
                                ("informing_asymmetry", r"Informing Asymmetry \citep{li2026hiddenbench}"),
                                ("tom", r"Theory of mind \citep{li2023tom}"),
                                ("reveal_all", r"Reveal-All \citep{li2026hiddenbench}"),
                                ("share_on_request", r"Share-on-request \citep{peng2026communication}")]),
    ("Orchestration", [("secretary", r"Secretary \citep{li2026hiddenbench}"),
                       ("consilience", r"Consilience \citep{babu2026consilience}")]),
]
OURS = ("reveal_missing", r"\textbf{Back-channel} (ours)")
METRICS = [("acc", True), ("ck", False), ("tok", False)]


def main_rows(model: str) -> dict:
    out = {}
    for _, methods in GROUPS + [(None, [OURS])]:
        for k, _ in methods:
            rows = select("main", model, method=k)
            out[k] = {"acc": task_mean(rows), "ck": task_mean(rows, "ck"), "tok": tokens(rows), "tasks": len(per_task(rows))}
    return out


def table1() -> dict:
    data = {m: main_rows(m) for m in ALL4}
    marks = {m: {metric: rank_marks({k: v[metric] for k, v in data[m].items()}, higher) for metric, higher in METRICS}
             for m in ALL4}
    row = lambda label, k: label + " & " + " & ".join(
        mark(f"{data[m][k][metric]:.1f}", marks[m][metric][k]) for m in ALL4 for metric, _ in METRICS) + r" \\"
    ncol = 1 + 3 * len(ALL4)
    L = [r"\setlength{\tabcolsep}{2.1pt}", r"\begin{tabular}{@{}l*{%d}{Y}@{}}" % (3 * len(ALL4)), r"\toprule",
         " & " + " & ".join(r"\multicolumn{3}{c}{\spill{" + NAMES[m] + "}}" for m in ALL4) + r" \\",
         "".join(r"\cmidrule(lr){%d-%d}" % (2 + 3 * i, 4 + 3 * i) for i in range(len(ALL4))),
         "Method & " + " & ".join([r"Acc.$\uparrow$ & CK$\downarrow$ & Tok.$\downarrow$"] * len(ALL4)) + r" \\",
         r"\midrule"]
    for name, methods in GROUPS:
        if name:
            L += [r"\addlinespace[3pt]", r"\grouprow{%d}{%s}" % (ncol, name)]
        L += [row((r"\ind " if name else "") + label, k) for k, label in methods]
    L += [r"\addlinespace[3pt]", r"\rowcolor{oursrow}" + row(OURS[1], OURS[0]), r"\bottomrule", r"\end{tabular}"]
    full = {m: task_mean(select("references", m, method="full_information")) for m in ALL4}  # Table 3 reference
    write("table1_main.tex", L)
    print("  back-channel vs. the most accurate baseline (task bootstrap, Wilcoxon):")
    for m in ALL4:
        best = max((k for k in data[m] if k != "reveal_missing"), key=lambda k: data[m][k]["acc"])
        p = paired(per_task(select("main", m, method="reveal_missing")), per_task(select("main", m, method=best)))
        print(f"    {NAMES[m]:15s} {data[m]['reveal_missing']['acc']:.1f} vs {best} {data[m][best]['acc']:.1f}: "
              f"{p['diff']:+.1f} [{p['ci'][0]:.1f}, {p['ci'][1]:.1f}] p={p['p']:.2g}; full information {full[m]:.1f}")
    return full


# Table 2: ablations ----------------------------------------------------------------------------------------------
def table2() -> None:
    rows = [(r"\rowcolor{oursrow}\textbf{Back-channel} (ours)", "main", "reveal_missing"),
            (r"\ind Informing Asymmetry", "main", "informing_asymmetry"),
            (r"\ind Random disclosure", "ablations", "reveal_missing_random"),
            (r"\ind Unlimited length", "ablations", "default_unlimited")]
    cells = lambda exp, k, m: (task_mean(select(exp, m, method=k)), task_mean(select(exp, m, method=k), "ck"),
                               tokens(select(exp, m, method=k)))
    L = [r"\begin{tabular}{@{}l*{12}{Y}@{}}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{3}{c}{" + (r"\spill{" + NAMES[m] + "}" if m == "qwen36_plus" else NAMES[m])
                            + "}" for m in ALL4) + r" \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
         "Variant & " + " & ".join([r"Acc.$\uparrow$ & CK$\downarrow$ & Tok.$\downarrow$"] * 4) + r" \\", r"\midrule"]
    for i, (label, exp, k) in enumerate(rows):
        if i == 1:
            L += [r"\addlinespace[3pt]", r"\grouprow{13}{What the agents are told or disclose}"]
        L.append(label + " & " + " & ".join(f"{v:.1f}" for m in ALL4 for v in cells(exp, k, m)) + r" \\")
    L += [r"\addlinespace[3pt]", r"\grouprow{13}{Rounds $T = 1 / 3 / 5 / 10$, accuracy}"]
    for label, k in (("Back-channel", "reveal_missing"), ("Default", "default")):
        accs = {m: "/".join(f"{task_mean(select('rounds', m, method=k, rounds=t)):.1f}" for t in (1, 3, 5, 10))
                for m in ALL4}
        L.append(r"\ind " + label + " & " + " & ".join(r"\multicolumn{3}{c}{{\scriptsize " + accs[m] + "}}"
                                                       for m in ALL4) + r" \\")
    write("table2_ablations.tex", L + [r"\bottomrule", r"\end{tabular}"])


# Tables 3 and 10: orchestrator-worker -----------------------------------------------------------------------------
NS = (2, 3, 5, 9, 17)


def ow_family(r: dict) -> str:
    s = r["spec"]
    if s["name"] == "kvcomm":
        return f"kvcomm_r{s['ratio']}"
    if s["name"] == "latentmas":
        return f"latentmas_m{s['m']}"
    return s["name"]


def ow_cells(model: str) -> dict:
    cells = defaultdict(dict)
    for exp in ("orchestrator_worker", "orchestrator_worker_kv"):
        for r in select(exp, model):
            if not r["spec"].get("random_keep"):
                cells[(ow_family(r), bool(r["spec"].get("backchannel")))][(r["task"], r["n"], r["k"], r["session"])] = r
    return cells


def ow_stats(cells: dict, fam: str) -> dict:
    """Accuracy pooled over N, k, tasks and sessions; Blind and BC sessions paired by (task, N, k, session)."""
    a, b = cells.get((fam, False), {}), cells.get((fam, True), {})
    out = {"blind": 100 * st.mean(r["acc"] for r in a.values())}
    if not b:
        return out
    common = [s for s in a if s in b]
    by_n = {n: {"blind": 100 * st.mean(a[s]["acc"] for s in common if s[1] == n),
                "bc": 100 * st.mean(b[s]["acc"] for s in common if s[1] == n),
                "mb_blind": st.mean(total_bytes(a[s]) for s in common if s[1] == n) / 1e6,
                "mb_bc": st.mean(total_bytes(b[s]) for s in common if s[1] == n) / 1e6}
            for n in NS if any(s[1] == n for s in common)}
    return out | {"bc": 100 * st.mean(r["acc"] for r in b.values()),
                  "saved": st.mean(map(total_bytes, a.values())) / st.mean(map(total_bytes, b.values())),
                  "by_n": by_n, **mcnemar({s: a[s]["acc"] for s in a}, {s: b[s]["acc"] for s in b})}


def table3_10(full: dict) -> None:
    data = {}
    for m in OPEN:
        cells = ow_cells(m)
        data[m] = {f: ow_stats(cells, f) for f in sorted({f for f, _ in cells})}
        lat = [f for f in data[m] if f.startswith("latentmas_m") and "bc" in data[m][f]]
        best = max(lat, key=lambda f: data[m][f]["blind"])
        data[m]["latentmas_best"] = data[m][best] | {"m": best[len("latentmas_m"):]}

    def pair(m, fam):
        r = data[m][fam]
        a, b = f"{r['blind']:.1f}", f"{r['bc']:.1f}"
        a, b = (a, r"\textbf{" + b + "}") if r["bc"] > r["blind"] else (r"\textbf{" + a + "}", b)
        return f"{a} & {b}" + r"\chg{" + signed(r["bc"] - r["blind"]) + "}"

    def saved(fam):
        lo, hi = (f"{f(data[m][fam]['saved'] for m in OPEN):.1f}" for f in (min, max))
        return (lo if lo == hi else f"{lo}--{hi}") + r"$\times$"

    groups = [("Text", [("verbatim", "Verbatim text"), ("summary", "Summary (45 words)")]),
              ("Key--value relay", [("kv_full", "Full KV"), ("kv_int4", "KV int4"), ("kvcomm_r0.3", "KVComm $r = 0.3$"),
                                    ("kvcomm_r0.7", "KVComm $r = 0.7$"), ("latentmas_best", "LatentMAS (best $m$)")])]
    L = [r"\begin{tabular}{@{}lrlrlr@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Ministral 3 3B} & \multicolumn{2}{c}{Gemma 4 E4B} & Bytes \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Protocol & Blind & BC & Blind & BC & saved \\", r"\midrule",
         r"\grouprow{6}{References}",
         r"\ind Decider alone & " + " & ".join(r"\multicolumn{2}{c}{" + f"{data[m]['alone']['blind']:.1f}" + "}"
                                              for m in OPEN) + r" & \\",
         r"\ind Full information & " + " & ".join(r"\multicolumn{2}{c}{" + f"{full[m]:.1f}" + "}" for m in OPEN)
         + r" & \\"]
    for group, rows in groups:
        L += [r"\addlinespace[3pt]", r"\grouprow{6}{" + group + "}"]
        L += [r"\ind " + label + " & " + " & ".join(pair(m, fam) for m in OPEN) + " & " + saved(fam) + r" \\"
              for fam, label in rows]
    write("table3_orchestrator_worker.tex", L + [r"\bottomrule", r"\end{tabular}"])

    K = [r"\begin{tabular}{@{}l" + "r" * (len(NS) + 1) + "@{}}", r"\toprule",
         r"$r$ & " + " & ".join(f"$N = {n}$" for n in NS) + r" & Pooled \\", r"\midrule"]
    for i, m in enumerate(OPEN):
        K += ([r"\addlinespace[3pt]"] if i else []) + [r"\grouprow{" + str(len(NS) + 2) + "}{" + NAMES[m] + "}"]
        for r_ in ("0.1", "0.3", "0.5", "0.7"):
            s = data[m][f"kvcomm_r{r_}"]
            K.append(r"\ind " + r_ + " & " + " & ".join(
                [f"{s['by_n'][n]['blind']:.1f}/{s['by_n'][n]['bc']:.1f}" for n in NS] + [f"{s['blind']:.1f}/{s['bc']:.1f}"])
                + r" \\")
    write("table10_kvcomm.tex", K + [r"\bottomrule", r"\end{tabular}"])

    print("  orchestrator-worker, Blind -> BC (McNemar over paired sessions):")
    for m in OPEN:
        for fam, r in data[m].items():
            if "bc" in r:
                print(f"    {NAMES[m]:15s} {fam:16s} {r['blind']:5.1f} -> {r['bc']:5.1f} ({r['bc'] - r['blind']:+5.1f}) "
                      f"{r['up']}/{r['down']} p={r['p']:.2g} bytes saved {r['saved']:.2f}x" + (f" m={r['m']}" if "m" in r else ""))
        for fam in ("summary", "kv_full"):
            print(f"    {NAMES[m]:15s} {fam} by N: " + "  ".join(
                f"{n}: {v['blind']:.1f}->{v['bc']:.1f} [{v['mb_blind']:.3g}->{v['mb_bc']:.3g} MB]"
                for n, v in data[m][fam]["by_n"].items()))


# Table 4: BC-HP --------------------------------------------------------------------------------------------------
def table4() -> None:
    methods = [("default", "Default"), ("informing_asymmetry", "Informing Asymmetry"),
               ("tom", "Theory-of-mind prompting"), ("reveal_all", "Reveal-All"),
               ("reveal_missing", r"\textbf{Back-channel}")]
    models = ["gemma4_e4b", "ministral3_3b"]
    v = {(m, k): (task_mean(select("bcp_main", m, method=k)), task_mean(select("bcp_main", m, method=k), "ck"),
                  tokens(select("bcp_main", m, method=k))) for m in models for k, _ in methods}
    best = {(m, j): (max if j == 0 else min)((k for k, _ in methods), key=lambda k: round(v[(m, k)][j], 1))
            for m in models for j in range(3)}
    L = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{Gemma 4 E4B} & \multicolumn{3}{c}{Ministral 3 3B} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Method & Acc.$\uparrow$ & CK$\downarrow$ & Tok.$\downarrow$ & Acc.$\uparrow$ & CK$\downarrow$ & Tok.$\downarrow$ \\",
         r"\midrule"]
    for k, label in methods:
        cells = [mark(f"{v[(m, k)][j]:.1f}", "best" if best[(m, j)] == k else None) for m in models for j in range(3)]
        L.append((r"\rowcolor{oursrow}" if k == "reveal_missing" else "") + label + " & " + " & ".join(cells) + r" \\")
    write("table4_bchp.tex", L + [r"\bottomrule", r"\end{tabular}"])
    g = {k: per_task(select("bcp_main", "gemma4_e4b", method=k)) for k in ("reveal_missing", "reveal_all")}
    p = paired(g["reveal_missing"], g["reveal_all"])
    print(f"  BC-HP, Gemma, back-channel - Reveal-All: {p['diff']:+.1f} [{p['ci'][0]:.1f}, {p['ci'][1]:.1f}] p={p['p']:.2g}")


# Table 5: holdings or history ------------------------------------------------------------------------------------
def table5() -> None:
    m = "gemma4_e4b"
    rows = {"reveal_all": select("main", m, method="reveal_all"), "reveal_unique": select("reveal_unique", m),
            "reveal_missing": select("main", m, method="reveal_missing")}
    tasks = set.intersection(*(set(per_task(r)) for r in rows.values()))
    v = {k: {"acc": task_mean(r, tasks=tasks), "ck": task_mean(r, "ck", tasks), "tok": tokens(r)} for k, r in rows.items()}
    marks = {metric: rank_marks({k: x[metric] for k, x in v.items()}, higher) for metric, higher in METRICS}
    labels = [("reveal_all", "Reveal-All", "$N$"), ("reveal_unique", "Reveal-Unique", "1"),
              ("reveal_missing", r"\textbf{Back-channel}", "0")]
    L = [r"\begin{tabular}{@{}lcrrr@{}}", r"\toprule",
         r"Protocol & Shared & Acc.$\uparrow$ & CK$\downarrow$ & Tok.$\downarrow$ \\", r"\midrule"]
    for k, label, shared in labels:
        L.append((r"\rowcolor{oursrow}" if k == "reveal_missing" else "") + f"{label} & {shared} & " + " & ".join(
            mark(f"{v[k][metric]:.1f}", marks[metric][k]) for metric, _ in METRICS) + r" \\")
    write("table5_reveal_unique.tex", L + [r"\bottomrule", r"\end{tabular}"])
    for a, b in (("reveal_unique", "reveal_all"), ("reveal_missing", "reveal_unique")):
        p = paired(per_task(rows[a]), per_task(rows[b]))
        print(f"  {a} - {b}: {p['diff']:+.1f} [{p['ci'][0]:.1f}, {p['ci'][1]:.1f}] p={p['p']:.2g} "
              f"tasks better/worse {p['better']}/{p['worse']}")


# Table 7: relay dose-response ------------------------------------------------------------------------------------
def relay(exp: str, model: str) -> dict:
    """Change from the instance without added caches (e = 0) of the same task and session, pooled over e."""
    rows = select(exp, model)
    base = {(r["task"], r["session"]): r for r in rows if r["e"] == 0}
    out = {}
    for v in ("held", "new", "filler"):
        d = [(r["acc"] - base[(r["task"], r["session"])]["acc"], r["ck"] - base[(r["task"], r["session"])]["ck"])
             for r in rows if r["variant"] == v and (r["task"], r["session"]) in base]
        out[v] = {"acc": 100 * st.mean(x for x, _ in d), "ck": 100 * st.mean(y for _, y in d), "pairs": len(d)}
    return out


def table7() -> None:
    L = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{3}{c}{Accuracy} & \multicolumn{3}{c}{CK share} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Model & Channel & held & new & filler & held & new & filler \\", r"\midrule"]
    for i, m in enumerate(OPEN):
        if i:
            L.append(r"\addlinespace[2pt]")
        for j, (exp, channel) in enumerate((("relay_dose", "text"), ("relay_dose_kv", "KV int4"))):
            d = relay(exp, m)
            L.append((NAMES[m] if j == 0 else "") + f" & {channel} & " + " & ".join(
                signed(d[v][metric]) for metric in ("acc", "ck") for v in ("held", "new", "filler")) + r" \\")
            print(f"  relay {exp} {NAMES[m]}: pairs per cell {sorted({x['pairs'] for x in d.values()})}")
    write("table7_relay.tex", L + [r"\bottomrule", r"\end{tabular}"])


# Table 8: information sampling -----------------------------------------------------------------------------------
def table8() -> None:
    s = CODING["scaling"]["gemma4_e4b"]["sampling"]
    adv = lambda c: f"{100 * c['gap_observed']:.1f} / {100 * c['gap_predicted']:.1f} ({c['ratio']:.2f})"
    L = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule", r" & Gemma 4 E4B & \textit{Human groups} \\", r"\midrule",
         rf"Mention rate, shared (\%) & {100 * s['4']['pM_s']:.1f} & \\",
         rf"Mention rate, hidden (\%) & {100 * s['4']['pM_h']:.1f} & \\", r"\addlinespace[2pt]",
         r"Advantage, $N = 4$ & " + adv(s["4"]) + r" & \textit{20.9 / 37.9 (0.55)} \\",  # Reimer et al. (2010)
         r"Advantage, $N = 17$ & " + adv(s["17"]) + r" & \\", r"\bottomrule", r"\end{tabular}"]
    write("table8_sampling.tex", L)
    pairs, agree, kappa = CODING["scaling"]["gemma4_e4b"]["reliability"]
    print(f"  coder reliability (scaling, Gemma): {pairs:,} pairs, {100 * agree:.1f}% agreement, kappa {kappa:.2f}")
    print("  echo share of Default: " + ", ".join(f"N={k.split('|')[1]} {v['echo']:.0f}%"
                                                 for k, v in CODING["scaling"]["gemma4_e4b"]["echo"].items()
                                                 if k.startswith("default|")))
    for m in OPEN:
        r, o = CODING["ow_reach"][m], CODING["ow_sampling"][m]
        print(f"  {NAMES[m]} orchestrator-worker summaries: reach " + ", ".join(
            f"N={n} {v['reach']:.1f}% (acc {v['acc']:.1f}%, shared mentions {v['shared_mentions']:.1f})" for n, v in r.items()))
        print("    sampling " + ", ".join(f"N={n} pM_s {v['pM_s']:.1f} pM_h {v['pM_h']:.1f} ratio "
                                       + (f"{v['ratio']:.2f}" if v["ratio"] is not None else "--")
                                       + f" echo {v['echo_share']:.1f}" for n, v in o.items())
              + f"; kappa {CODING['ow_reliability'][m][2]:.2f}")


# Table 6: original members in the scaling run -------------------------------------------------------------------
def table6() -> None:
    d, ns = MEMBERS["gemma4_e4b"], (4, 5, 7, 9, 17)
    methods = [("default", "Default"), ("tom", "Theory of mind"), ("bandmas", "BANDMAS"), ("reveal_all", "Reveal-All"),
               ("reveal_missing", r"\textbf{Back-channel}")]
    v = {(k, n): d[f"{k}|{n}"]["original"]["mean"] for k, _ in methods for n in ns}
    marks = {n: rank_marks({k: v[(k, n)] for k, _ in methods}, True) for n in ns}
    L = [r"\begin{tabular}{@{}l" + "r" * len(ns) + "@{}}", r"\toprule", "Method & " + " & ".join(f"$N = {n}$" for n in ns)
         + r" \\", r"\midrule",
         r"\textit{Before the discussion} & " + " & ".join(f"\\textit{{{d[f'default|{n}']['original_initial']['mean']:.1f}}}"
                                                          for n in ns) + r" \\", r"\addlinespace[3pt]"]
    for k, label in methods:
        L.append((r"\rowcolor{oursrow}" if k == "reveal_missing" else "") + label + " & "
                 + " & ".join(mark(f"{v[(k, n)]:.1f}", marks[n][k]) for n in ns) + r" \\")
    write("table6_original_members.tex", L + [r"\bottomrule", r"\end{tabular}"])
    print("  original members, Default: " + ", ".join(f"N={n} {v[('default', n)]:.1f} (all agents "
                                                     f"{d[f'default|{n}']['all']['mean']:.1f})" for n in ns))


# Tables 9 and 11: recorded values --------------------------------------------------------------------------------
def recorded() -> None:
    t9 = RECORDED["table9_reworded_relay"]
    L = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Full forwarding} & \multicolumn{2}{c}{Fingerprints} & \multicolumn{2}{c}{List} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}", r"Model & Acc. & Bytes & Acc. & Bytes & Acc. & Bytes \\",
         r"\midrule"]
    for i, (bench, rows) in enumerate(t9["rows"].items()):
        L += ([r"\addlinespace[3pt]"] if i else []) + [r"\grouprow{7}{" + bench + "}"]
        for m, cells in rows.items():
            top = max(c[0] for c in cells)
            L.append(r"\ind " + NAMES[m] + " & " + " & ".join(
                mark(f"{a:.1f}", "best" if a == top else None) + f" & {b}" for a, b in cells) + r" \\")
    write("table9_reworded_relay.tex", L + [r"\bottomrule", r"\end{tabular}"])
    t11 = RECORDED["table11_greedy_orchestrator_worker"]
    L = [r"\begin{tabular}{@{}lrlrl@{}}", r"\toprule", r" & \multicolumn{2}{c}{Ministral 3 3B} & \multicolumn{2}{c}{Gemma 4 E4B} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Protocol & Blind & BC & Blind & BC \\", r"\midrule",
         r"\grouprow{5}{References}"]
    for label, key in (("Decider alone", "alone"), ("Full information", "full_information")):
        L.append(r"\ind " + label + " & " + " & ".join(r"\multicolumn{2}{c}{" + f"{t11[key][m]:.1f}" + "}" for m in OPEN) + r" \\")
    for group, rows in (("Text", [("verbatim", "Verbatim text"), ("summary", "Summary (45 words)")]),
                        ("Key--value relay", [("kv_full", "Full KV"), ("kv_int4", "KV int4"),
                                              ("kvcomm_r0.3", "KVComm $r = 0.3$"), ("kvcomm_r0.7", "KVComm $r = 0.7$")])):
        L += [r"\addlinespace[3pt]", r"\grouprow{5}{" + group + "}"]
        for fam, label in rows:
            L.append(r"\ind " + label + " & " + " & ".join(
                f"{a:.1f} & " + r"\textbf{" + f"{b:.1f}" + "}" + r"\chg{" + signed(d) + "}"
                for a, b, d in (t11[fam][m] for m in OPEN)) + r" \\")
    write("table11_greedy.tex", L + [r"\bottomrule", r"\end{tabular}"])


if __name__ == "__main__":
    full = table1()
    table2()
    table3_10(full)
    table4()
    table5()
    table6()
    table7()
    table8()
    recorded()

"""The information sampling model on coded discussions (Section 4.6) and the Proposition A.1 prediction."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def session_sampling(row: dict, codes: dict) -> dict | None:
    """Mention and discussion rates of one session; None if a message is not coded yet. Every message reaches all
    other agents, so a conveyed unit is an echo for a recipient that holds it or has received it before."""
    names, holdings = row["names"], [set(h) for h in row["holdings"]]
    holders = defaultdict(int)
    for h in holdings:
        for u in h:
            holders[u] += 1
    n = len(names)
    shared = {u for u, c in holders.items() if c == n}
    said = [set() for _ in names]
    turns = [defaultdict(int) for _ in names]  # how many of its messages convey each unit
    received = [set() for _ in names]
    deliveries = echoes = 0
    for i, m in enumerate(row["messages"]):
        if m["speaker"] not in names:
            continue
        conveyed = codes.get((row["key"], i))
        if conveyed is None:
            return None
        s = names.index(m["speaker"])
        said[s] |= conveyed
        for u in conveyed:
            turns[s][u] += 1
        for u in conveyed:
            for j in range(n):
                if j != s:
                    deliveries += 1
                    echoes += u in holdings[j] or u in received[j]
                    received[j].add(u)
    pairs = [(u in shared, u in said[i], turns[i][u]) for i, h in enumerate(holdings) for u in h]
    mentioned = set().union(*said)
    hidden = [u for u in holders if u not in shared]
    return {"n": n, "pM_s": np.mean([x for s, x, _ in pairs if s]),
            "pM_h": np.mean([x for s, x, _ in pairs if not s]) if hidden else np.nan,
            "mu_s": np.mean([c for s, _, c in pairs if s]), "mu_h": np.mean([c for s, _, c in pairs if not s]) if hidden else np.nan,
            "n_shared": len(shared), "n_hidden": len(hidden),
            "hidden_coverage": np.mean([u in mentioned for u in hidden]) if hidden else np.nan,
            "echo_share": echoes / deliveries if deliveries else np.nan,
            "p": np.mean([x for _, x, _ in pairs]), "pD_s": np.mean([u in mentioned for u in shared]),
            "pD_h": np.mean([u in mentioned for u in hidden]) if hidden else np.nan,
            "holders_s": [holders[u] for u in shared], "holders_h": [holders[u] for u in hidden],
            "deliveries": deliveries, "echoes": echoes}


def sampling_table(rows: list[dict], codes: dict) -> dict[tuple[str, int], dict]:
    """(method, N) -> mention rates, discussion rates, observed and predicted advantage of shared facts, echo share."""
    cells = defaultdict(list)
    for r in rows:
        s = session_sampling(r, codes)
        if s is not None:
            cells[(r["method"], s["n"])].append(s)
    out = {}
    for key, ss in sorted(cells.items()):
        p = np.mean([s["p"] for s in ss])
        exp_s = np.mean([1 - (1 - p) ** c for s in ss for c in s["holders_s"]])
        exp_h = np.mean([1 - (1 - p) ** c for s in ss for c in s["holders_h"]])
        obs = np.nanmean([s["pD_s"] for s in ss]) - np.nanmean([s["pD_h"] for s in ss])
        mu_s, mu_h = np.mean([s["mu_s"] for s in ss]), np.nanmean([s["mu_h"] for s in ss])
        pm_h = np.nanmean([s["pM_h"] for s in ss])
        out[key] = {"sessions": len(ss), "pM_s": np.mean([s["pM_s"] for s in ss]), "pM_h": pm_h,
                    "mu_s": float(mu_s), "mu_h": float(mu_h),
                    "hidden_coverage": float(np.nanmean([s["hidden_coverage"] for s in ss])),
                    "echo_predicted": float(np.mean([predicted_echo_share(s["n_shared"], s["n_hidden"], s["n"], 1,
                                                                          q_h=pm_h, mu_s=mu_s, mu_h=mu_h)
                                                     for s in ss if s["n_hidden"]])),
                    "gap_observed": float(obs), "gap_predicted": float(exp_s - exp_h),
                    "ratio": float(obs / (exp_s - exp_h)) if exp_s != exp_h else np.nan,
                    "echo_share": sum(s["echoes"] for s in ss) / max(1, sum(s["deliveries"] for s in ss))}
    return out


def predicted_echo_share(n_shared: int, n_hidden: int, n: int, k: int, p_s: float | None = None,
                         p_h: float | None = None, *, q_h: float | None = None, mu_s: float | None = None,
                         mu_h: float | None = None) -> float:
    """Proposition A.1, expected-count echo share of a discussion. With one conveyance per holder at most, pass p_s
    and p_h. With repeated conveyances (Appendix A.5, remark 2) pass the expected numbers of conveying turns per
    holder mu_s, mu_h and the probability q_h that a holder conveys a hidden unit at least once: the deliveries scale
    with mu, the non-echo deliveries with 1 - (1 - q_h)^k."""
    mu_s, mu_h = (p_s if mu_s is None else mu_s), (p_h if mu_h is None else mu_h)
    q = 1 - (1 - (p_h if q_h is None else q_h)) ** k
    return 1 - n_hidden * q * (n - k) / ((n - 1) * (n_shared * n * mu_s + n_hidden * k * mu_h))


def coded_session_metrics(rows: list[dict], codes: dict) -> dict[str, dict]:
    """Row key -> echo share and hidden coverage of that session, for metrics.summarize(extra=...)."""
    out = {}
    for r in rows:
        s = session_sampling(r, codes)
        if s is not None:
            out[r["key"]] = {"echo_share": s["echo_share"], "hidden_coverage": s["hidden_coverage"]}
    return out

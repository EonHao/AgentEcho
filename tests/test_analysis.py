import numpy as np

from echo.analysis import coded_session_metrics, compare, predicted_echo_share, sampling_table, summarize


def _row(method, task, acc, votes=None, key=None, **kw):
    return {"method": method, "task_id": task, "accuracy": acc, "votes": votes or ["A"], "answer": "B",
            "tokens": {"input_tokens": 10, "output_tokens": 5, "reasoning_tokens": 0}, "key": key or f"{method}{task}",
            **kw}


def test_summary_and_paired_comparison():
    rows = [_row("a", f"t{i}", 1.0) for i in range(8)] + [_row("b", f"t{i}", 0.25) for i in range(8)]
    s = summarize(rows, {f"t{i}": "A" for i in range(8)})
    assert s["a"]["accuracy"][0] == 1.0 and s["b"]["ck_share"][0] == 1.0 and s["a"]["tokens"][0] == 15
    c = compare({f"t{i}": 1.0 for i in range(8)}, {f"t{i}": 0.25 for i in range(8)})
    assert c["diff"] == 0.75 and c["p"] < 0.01 and c["tasks"] == 8


def test_sampling_and_echo():
    # two agents; shared s held by both, hidden h0 by agent 0 and h1 by agent 1
    row = {"key": "k", "method": "default", "names": ["P1", "P2"], "holdings": [["s", "h0"], ["s", "h1"]],
           "messages": [{"speaker": "P1", "text": "x"}, {"speaker": "P2", "text": "y"}, {"speaker": "P1", "text": "z"}]}
    codes = {("k", 0): {"s", "h0"}, ("k", 1): {"h1"}, ("k", 2): {"h0"}}
    t = sampling_table([row], codes)[("default", 2)]
    assert t["pM_s"] == 0.5 and t["pM_h"] == 1.0
    assert t["echo_share"] == 2 / 4  # s (held by P2) and the repeated h0 are echoes; h0 and h1 first time are not
    assert np.isclose(t["gap_observed"], 1.0 - 1.0)


def test_proposition_a1_matches_closed_form():
    assert np.isclose(predicted_echo_share(4, 4, 4, 1, 0.4, 0.85),
                      1 - 4 * 0.85 * 3 / (3 * (4 * 4 * 0.4 + 4 * 0.85)))


def test_cells_split_rounds_and_agents():
    rows = [_row("a", "t1", 1.0, key="k1", rounds=1, n_agents=4), _row("a", "t1", 0.0, key="k2", rounds=5, n_agents=4),
            _row("b", "t1", 0.5, key="k3", rounds=5, n_agents=4)]
    s = summarize(rows, {})
    assert set(s) == {"a T=1", "a T=5", "b"} and s["a T=1"]["accuracy"][0] == 1.0


def test_coded_metrics_and_repeated_conveyance():
    row = {"key": "k", "method": "m", "task_id": "t", "names": ["P1", "P2"], "holdings": [["s", "h0"], ["s", "h1"]],
           "messages": [{"speaker": "P1", "text": "x"}, {"speaker": "P2", "text": "y"}, {"speaker": "P1", "text": "z"}]}
    codes = {("k", 0): {"s", "h0"}, ("k", 1): set(), ("k", 2): {"h0"}}
    m = coded_session_metrics([row], codes)["k"]
    assert m["hidden_coverage"] == 0.5 and m["echo_share"] == 2 / 3
    t = sampling_table([row], codes)[("m", 2)]
    assert t["mu_h"] == 1.0 and t["mu_s"] == 0.5  # P1 conveys h0 in two turns, P2 never conveys h1
    assert np.isclose(predicted_echo_share(4, 4, 4, 1, 0.4, 0.85),
                      predicted_echo_share(4, 4, 4, 1, q_h=0.85, mu_s=0.4, mu_h=0.85))

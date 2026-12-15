import json
import random

from echo.tasks import browsecomp as B
from echo.tasks import load_dataset, make_setup


def _row(qid, n_ev=4):
    q = "Which composer wrote an opera set in Lisbon that premiered in 1901?"
    filler = " ".join(f"word{i}" for i in range(400))
    ev = [{"docid": f"e{i}", "text": f"{filler}\n\nThe opera set in Lisbon premiered in 1901, clue {i}.\n\n{filler}"}
          for i in range(n_ev)]
    neg = [{"docid": f"n{i}", "text": f"An opera composer in Lisbon, candidate {i}. {filler}"} for i in range(B.NEGATIVES + 5)]
    return {"query_id": qid, "query": q, "answer": "Composer X", "evidence_docs": ev, "negative_docs": neg}


def test_excerpt_keeps_the_relevant_passage_within_budget():
    x = B.excerpt(_row("1")["evidence_docs"][0]["text"], _row("1")["query"], words=60)
    assert "Lisbon premiered in 1901" in x and len(x.split()) <= 70


def test_pool_task_roundtrip(tmp_path):
    pool = B.build_pool([_row("1"), _row("2", n_ev=2)])
    assert list(pool) == ["1"] and len(pool["1"]["hidden"]) == 4 and len(pool["1"]["negatives"]) == B.NEGATIVES
    t = B.make_task("1", pool["1"], [n["text"] for n in pool["1"]["negatives"][:2]], ["Composer X", "Y", "Z"], "Y")
    assert sorted(t.options) == ["Composer X", "Y", "Z"] and t.answer == "Composer X" and t.ck_option == "Y"
    assert "Lisbon" in t.description and all(o in t.description for o in t.options)
    assert [u.shared for u in t.shared] == [True, True] and len(t.hidden) == 4
    p = tmp_path / "tasks.json"
    p.write_text(json.dumps({"tasks": [B.task_to_json(t)]}))
    (back,) = B.load_tasks(p)
    assert back.shared == t.shared and back.hidden == t.hidden and back.options == t.options
    s = make_setup(back, 4, random.Random(0))
    assert all(sum(not u.shared for u in h) == 1 for h in s.holdings)


def test_unknown_dataset_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        load_dataset("nope")


def test_shared_units_split_a_single_excerpt():
    assert B.shared_units(["a", "b", "c", "d"]) == ["a", "b", "c"]
    assert B.shared_units(["p1 … p2 … p3 … p4"]) == ["p1", "p2 … p3", "p4"]
    assert B.shared_units(["p1 … p2"]) == ["p1", "p2"] and B.shared_units(["p1"]) == ["p1"]


def test_hidden_profile_tasks_per_model(tmp_path, monkeypatch):
    from echo.runner.plan import expand
    monkeypatch.setattr(B, "HIDDEN_PROFILE", tmp_path)
    (tmp_path / "m.json").write_text(json.dumps({"tasks": ["bcp1"]}))
    assert B.hidden_profile_ids("m") == ["bcp1"]
    pool = B.build_pool([_row("1"), _row("2")])
    ts = [B.make_task(q, pool[q], ["s"], ["Composer X", "Y", "Z"], "Y") for q in ("1", "2")]
    exp = {"name": "e", "tasks": B.hidden_profile_ids("m"), "agents": "native", "rounds": 5, "sessions": 2, "methods": ["default"]}
    assert {j.task_id for j in expand(exp, ts)} == {"bcp1"}
    import pytest
    with pytest.raises(FileNotFoundError):
        B.hidden_profile_ids("other")

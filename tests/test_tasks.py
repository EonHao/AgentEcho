import random

from echo.tasks import make_setup


def test_hiddenbench_tasks(tasks):
    assert len(tasks) == 65
    assert sum(len(t.hidden) == 4 for t in tasks) == 58 and sum(len(t.hidden) == 3 for t in tasks) == 7
    assert all(t.answer in t.options for t in tasks)
    ids = [u.id for t in tasks for u in t.shared + t.hidden]
    assert len(ids) == len(set(ids))


def test_setup_distributes_one_hidden_fact_per_agent(tasks):
    task = tasks[0]
    s = make_setup(task, len(task.hidden) + 3, random.Random(1))
    hidden = [u for h in s.holdings for u in h if not u.shared]
    assert sorted(u.id for u in hidden) == sorted(u.id for u in task.hidden)
    assert all(set(task.shared) <= set(h) for h in s.holdings)
    assert sum(any(not u.shared for u in h) for h in s.holdings) == len(task.hidden)  # three agents hold shared only
    assert sorted(s.options) == sorted(task.options)
    assert make_setup(task, 4 + 3, random.Random(1)) == s  # seeded


def test_rewording_skips_filtered_samples_and_leaves_out_a_unit_it_cannot_reword(tmp_path, monkeypatch):
    from echo.llm.base import Completion
    from echo.tasks import rewording as R
    from echo.tasks.schema import Task, Unit
    monkeypatch.setattr(R, "REWORDINGS", tmp_path / "rewordings.json")

    class Model:
        n = 0
        def chat(self, messages, *, key):
            Model.n += 1
            if "blocked" in messages[0]["content"] or Model.n == 1:  # the first sample of all is filtered too
                return Completion("I'm sorry, but I cannot assist with that request.", finish_reason="content_filter")
            return Completion(f"wording {Model.n}", finish_reason="stop")
    shared = (Unit("t-s0", "fine fact", True), Unit("t-s1", "blocked fact", True))
    task = Task("t", "t", "d", ("A", "B"), "A", shared, ())
    done = R.build_rewordings(Model(), [task], workers=1)
    assert set(done) == {"t-s0"} and len(set(done["t-s0"])) == 3
    assert all("sorry" not in w for w in done["t-s0"])

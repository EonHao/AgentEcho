import json
import random

import pytest

from echo.llm import MockModel
from echo.tasks import load_tasks, make_setup


@pytest.fixture(autouse=True)
def _no_gateway_refusal(tmp_path, monkeypatch):
    """Tests never see the real results/GATEWAY_REFUSED of a machine whose gateway is refusing."""
    from echo.llm import openai_compat
    monkeypatch.setattr(openai_compat, "REFUSED", tmp_path / "GATEWAY_REFUSED")


@pytest.fixture(scope="session")
def tasks():
    return load_tasks()


@pytest.fixture
def setup4(tasks):
    task = next(t for t in tasks if len(t.hidden) == 4)
    return make_setup(task, 4, random.Random(0))


def scripted_model(vote_for):
    """Speaks '<agent>@<tag>'; votes for `vote_for` with rationale '<agent> <tag>'."""
    def fn(messages, key):
        name, tag = key.split("|")[-2:]
        if "JSON format" in messages[-1]["content"]:
            return json.dumps({"vote": vote_for, "rationale": f"{name} {tag}"})
        return f"{name}@{tag}"
    return MockModel(fn)

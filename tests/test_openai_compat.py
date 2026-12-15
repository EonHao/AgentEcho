from types import SimpleNamespace

import openai
import pytest
from openai import _exceptions

httpx = _exceptions.httpx2  # the HTTP client module openai is built on
from echo.llm import Cache, OpenAICompatModel

CFG = {"name": "stub", "model": "m", "base_url": "http://x", "max_tokens": 64, "sampling": {"temperature": 1.0},
       "retry_delay": 0.0}


def _chunk(content=None, finish=None, usage=None):
    choices = [SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=finish)] if content or finish else []
    return SimpleNamespace(choices=choices, usage=usage)


class Stub:
    def __init__(self, fail=0):
        self.requests, self.fail = [], fail
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **req):
        self.requests.append(req)
        if len(self.requests) <= self.fail:
            raise openai.InternalServerError("boom", response=httpx.Response(500, request=httpx.Request("POST", "http://x")),
                                             body=None)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5,
                                completion_tokens_details=SimpleNamespace(reasoning_tokens=3))
        return iter([_chunk("Hel"), _chunk("lo", "stop"), _chunk(usage=usage)])


def test_stream_usage_retry_and_cache(tmp_path):
    stub = Stub(fail=2)
    model = OpenAICompatModel(CFG, Cache(tmp_path / "c.sqlite"), client=stub)
    msgs = [{"role": "user", "content": "hi"}]
    out = model.chat(msgs, key="a")
    assert (out.text, out.input_tokens, out.output_tokens, out.reasoning_tokens, out.finish_reason) == \
           ("Hello", 10, 5, 3, "stop")
    assert len(stub.requests) == 3 and stub.requests[-1]["temperature"] == 1.0 and stub.requests[-1]["max_tokens"] == 64
    again = model.chat(msgs, key="a")
    assert again.cached and again.text == "Hello" and len(stub.requests) == 3
    model.chat(msgs, key="b")  # another session is another sample
    assert len(stub.requests) == 4


def test_client_errors_are_not_retried(tmp_path):
    class Bad(Stub):
        def create(self, **req):
            self.requests.append(req)
            raise openai.BadRequestError("bad", response=httpx.Response(400, request=httpx.Request("POST", "http://x")),
                                         body=None)
    stub = Bad()
    model = OpenAICompatModel(CFG, None, client=stub)
    try:
        model.chat([{"role": "user", "content": "x"}], key="a")
    except openai.BadRequestError:
        pass
    assert len(stub.requests) == 1


def test_error_inside_a_stream_is_retried():
    class Overloaded(Stub):
        def create(self, **req):
            if not self.requests:
                self.requests.append(req)
                def gen():
                    yield _chunk("He")
                    raise openai.APIError("Our servers are currently overloaded.", httpx.Request("POST", "http://x"),
                                          body=None)
                return gen()
            return super().create(**req)
    stub = Overloaded()
    model = OpenAICompatModel(CFG, None, client=stub)
    assert model.chat([{"role": "user", "content": "x"}], key="a").text == "Hello" and len(stub.requests) == 2


def test_replicas_keep_an_agent_on_one_server_and_fail_over():
    a, b = Stub(), Stub()
    model = OpenAICompatModel(CFG, None, client=[a, b])
    systems = [f"You are Person {i}." for i in range(8)]
    for s in systems:
        for turn in range(3):
            model.chat([{"role": "system", "content": s}, {"role": "user", "content": f"turn {turn}"}], key=f"{s}{turn}")
    by = {id(a): {r["messages"][0]["content"] for r in a.requests}, id(b): {r["messages"][0]["content"] for r in b.requests}}
    assert by[id(a)] and by[id(b)] and not by[id(a)] & by[id(b)]  # both used, no agent split across them
    assert len(a.requests) % 3 == 0 and len(b.requests) % 3 == 0
    down = Stub(fail=10**6)  # a replica that always fails: its requests go to the other one
    up = Stub()
    model = OpenAICompatModel(CFG, None, client=[down, up])
    for s in systems:
        assert model.chat([{"role": "system", "content": s}], key=s).text == "Hello"
    assert len(up.requests) == len(systems)


def test_a_busy_replica_hands_requests_to_the_other():
    a, b = Stub(), Stub()
    model = OpenAICompatModel({**CFG, "replica_slack": 2}, None, client=[a, b])
    msgs = [{"role": "system", "content": "You are Person 1."}]
    home = model._pick(msgs)
    model._inflight[home] = 3          # three requests of this process still running there
    assert model._pick(msgs) == 1 - home
    model._inflight[home] = 2          # within the slack: the agent stays on its replica
    assert model._pick(msgs) == home
    model._inflight = [0, 0]
    model.chat(msgs, key="x")
    assert model._inflight == [0, 0]


def test_responses_api_stream_and_cache_key(tmp_path):
    from types import SimpleNamespace as NS

    from echo.llm import Cache

    class Resp:
        def __init__(self):
            self.bodies = []
            self.responses = NS(create=self.create)

        def create(self, **body):
            self.bodies.append(body)
            usage = NS(input_tokens=11, output_tokens=7, output_tokens_details=NS(reasoning_tokens=4))
            return iter([NS(type="response.reasoning_summary_text.delta", delta="thinking"),
                         NS(type="response.output_text.delta", delta="He"), NS(type="response.output_text.delta", delta="llo"),
                         NS(type="response.completed", response=NS(usage=usage, status="completed", incomplete_details=None))])

    cfg = {**CFG, "api": "responses", "token_param": "max_completion_tokens"}
    cache = Cache(tmp_path / "c.sqlite")
    r = Resp()
    out = OpenAICompatModel(cfg, cache, client=r).chat([{"role": "user", "content": "hi"}], key="k")
    assert (out.text, out.input_tokens, out.output_tokens, out.reasoning_tokens, out.finish_reason) == ("Hello", 11, 7, 4, "stop")
    b = r.bodies[0]
    assert b["input"] == [{"role": "user", "content": "hi"}] and b["max_output_tokens"] == 64 and b["stream"]
    assert b["reasoning"] == {"summary": "auto"} and "messages" not in b
    # the same request through chat completions finds the cached answer: the cache key does not depend on the API
    again = OpenAICompatModel({**cfg, "api": "chat"}, cache, client=Stub()).chat([{"role": "user", "content": "hi"}], key="k")
    assert again.cached and again.text == "Hello"


def test_base_url_lists_replicas():
    model = OpenAICompatModel({**CFG, "base_url": "http://a/v1, http://b/v1"}, None)
    assert [str(c.base_url) for c in model.clients] == ["http://a/v1/", "http://b/v1/"]


def _open_cache(path):
    from echo.llm.cache import Cache
    c = Cache(path)
    c.put("k", {}, {"text": "x"})
    return c.get("k")["text"]


def test_cache_created_by_many_processes_at_once(tmp_path):
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(8) as pool:
        assert pool.map(_open_cache, [tmp_path / "c.sqlite"] * 8) == ["x"] * 8


def test_cache_write_that_stays_locked_is_skipped(tmp_path, capsys):
    import sqlite3

    from echo.llm.cache import Cache
    c = Cache(tmp_path / "c.sqlite")
    blocker = sqlite3.connect(tmp_path / "c.sqlite", isolation_level=None)
    blocker.execute("BEGIN EXCLUSIVE")
    c._conn().execute("PRAGMA busy_timeout=10")
    c.put("k", {}, {"text": "x"})
    assert "not stored" in capsys.readouterr().err
    blocker.execute("ROLLBACK")
    assert c._conn().execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL
    c.put("k", {}, {"text": "x"})
    assert c.get("k") == {"text": "x"}


@pytest.mark.parametrize("message", ["Error code: 403 - token quota is not enough",
                                     "Error code: 403 - Insufficient account balance"])
def test_a_refusal_for_good_stops_every_later_request(tmp_path, monkeypatch, message):
    from echo.llm import openai_compat
    monkeypatch.setattr(openai_compat, "REFUSED", tmp_path / "GATEWAY_REFUSED")

    class Broke(Stub):
        def create(self, **req):
            self.requests.append(req)
            raise openai.PermissionDeniedError(
                message,
                response=httpx.Response(403, request=httpx.Request("POST", "http://x")), body=None)
    stub = Broke()
    model = OpenAICompatModel(CFG, None, client=stub)
    for key in "ab":
        try:
            model.chat([{"role": "user", "content": "x"}], key=key)
        except openai_compat.GatewayRefused:
            pass
    assert len(stub.requests) == 1 and (tmp_path / "GATEWAY_REFUSED.x").exists()
    fresh = OpenAICompatModel(CFG, None, client=Stub())  # another process: the file still holds it back
    try:
        fresh.chat([{"role": "user", "content": "x"}], key="c")
        raise AssertionError("the refusal marker should hold the request back")
    except openai_compat.GatewayRefused:
        pass
    other = OpenAICompatModel({**CFG, "base_url": "https://other.example/v1"}, None, client=Stub())
    assert other.chat([{"role": "user", "content": "x"}], key="c").text  # another gateway is not held back

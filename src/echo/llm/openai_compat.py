"""Chat completions against any OpenAI-compatible endpoint: a hosted API for frontier models, a local vLLM server for
open models. Decoding comes only from the model config (configs/models/*.yaml).
`base_url` may list several replicas of one server, comma-separated. A request goes to the replica chosen by its first
message (an agent's system prompt), so an agent's growing conversation stays where its prefix is cached, unless that
replica has more than `replica_slack` (default 4) requests of this process in flight beyond the least busy one, which
then takes it: the sessions of one task share their agents' prompts, so affinity alone piles them onto one replica.
A retry after a failed attempt goes to the next replica.
`api: responses` sends the same request through the Responses API with streamed reasoning summaries: the stream then
carries events while the model reasons, so a proxy that drops connections idle for about a minute (chat completions
stay silent until reasoning ends) no longer cuts long reasoning. The request, and so
the cache key, is the same for both APIs."""
from __future__ import annotations

import hashlib
import os
import threading
import time
from urllib.parse import urlsplit

import openai
from openai import _exceptions

from ..config import ROOT, digest
from .base import Completion
from .cache import Cache

_RETRY = (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError)
# Refusals that hold for every later request (the account's quota or balance is used up, the gateway blocks this
# machine's IP).
# The first one writes a marker for that endpoint, results/GATEWAY_REFUSED.<host>; while it exists no request goes to
# that host, so queued runs fail at once instead of flooding it with refused requests. Other hosts keep running.
# Delete the file once the account works again.
_REFUSALS = ("quota is not enough", "Insufficient account balance", "ip_banned", "blocked your IP")
REFUSED = ROOT / "results" / "GATEWAY_REFUSED"


class GatewayRefused(RuntimeError):
    pass


class OpenAICompatModel:
    def __init__(self, cfg: dict, cache: Cache | None = None, client=None):
        self.cfg, self.name, self.cache = cfg, cfg["name"], cache
        key = os.environ.get(cfg.get("api_key_env") or "") or "EMPTY"
        urls = [u.strip() for u in str(cfg["base_url"]).split(",") if u.strip()]
        self.clients = (list(client) if isinstance(client, (list, tuple)) else [client]) if client else [
            openai.OpenAI(base_url=u, api_key=key, timeout=cfg.get("timeout", 600), max_retries=0) for u in urls]
        self._slots = threading.Semaphore(cfg.get("concurrency", 8))
        self._inflight, self._lock = [0] * len(self.clients), threading.Lock()
        self._host = urlsplit(urls[0] if urls else "").hostname or "local"

    @property
    def refused(self):
        return REFUSED.with_name(f"{REFUSED.name}.{self._host}")

    def request(self, messages: list[dict], key: str) -> dict:
        cfg = self.cfg
        req = {"model": cfg["model"], "messages": messages, cfg.get("token_param", "max_tokens"): cfg["max_tokens"],
               **cfg.get("sampling", {})}
        if cfg.get("extra_body"):
            req["extra_body"] = cfg["extra_body"]
        if cfg.get("seed"):
            req["seed"] = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
        return req

    def chat(self, messages: list[dict], *, key: str) -> Completion:
        req = self.request(messages, key)
        ck = digest({"request": req, "key": key})
        if self.cache and (hit := self.cache.get(ck)):
            out = Completion(**hit)
            out.cached = True
            return out
        with self._slots:
            out = self._call(req, self._pick(messages))
        if self.cache:
            self.cache.put(ck, req, out.to_dict())
        return out

    def _pick(self, messages: list[dict]) -> int:
        i = _replica(messages, len(self.clients))
        with self._lock:
            j = min(range(len(self.clients)), key=lambda r: (self._inflight[r], r != i))
            return j if self._inflight[i] - self._inflight[j] > self.cfg.get("replica_slack", 4) else i

    def _call(self, req: dict, first: int = 0) -> Completion:
        delay, err = self.cfg.get("retry_delay", 2.0), None
        if (marker := self.refused).exists():
            raise GatewayRefused(f"{marker} exists: {marker.read_text().strip()}")
        for attempt in range(self.cfg.get("retries", 6)):
            r = (first + attempt) % len(self.clients)
            with self._lock:
                self._inflight[r] += 1
            try:
                if self.cfg.get("api") == "responses":
                    return self._responses(req, self.clients[r])
                return self._stream(req, self.clients[r]) if self.cfg.get("stream", True) else self._once(req, self.clients[r])
            except _RETRY as e:
                err = e
            except openai.APIStatusError as e:
                if e.status_code < 500:
                    body = f"{e.message} {e.response.text if e.response is not None else ''}"
                    if any(s in body for s in _REFUSALS):
                        self.refused.parent.mkdir(parents=True, exist_ok=True)
                        self.refused.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC {self.name}: {body[:300]}\n")
                        raise GatewayRefused(body[:300]) from e
                    raise
                err = e
            except openai.APIError as e:  # an error event inside a stream, e.g. "servers are currently overloaded"
                err = e
            finally:
                with self._lock:
                    self._inflight[r] -= 1
            time.sleep(delay)
            delay = min(2 * delay, 60.0)
        raise err

    def _once(self, req: dict, client) -> Completion:
        t0 = time.time()
        resp = client.chat.completions.create(**req)
        choice = resp.choices[0]
        return Completion(choice.message.content or "", *_usage(resp.usage), finish_reason=choice.finish_reason or "",
                          latency=time.time() - t0)

    def _stream(self, req: dict, client) -> Completion:
        t0, parts, finish, usage = time.time(), [], "", None
        extra = {"stream_options": {"include_usage": True}} if self.cfg.get("stream_usage", True) else {}
        for chunk in client.chat.completions.create(**req, stream=True, **extra):
            usage = chunk.usage or usage
            for choice in chunk.choices or []:
                if choice.delta is not None and choice.delta.content:
                    parts.append(choice.delta.content)
                finish = choice.finish_reason or finish
        return Completion("".join(parts), *_usage(usage), finish_reason=finish, latency=time.time() - t0)


    def _responses(self, req: dict, client) -> Completion:
        body = {k: v for k, v in req.items() if k not in ("messages", "extra_body", "max_tokens", "max_completion_tokens")}
        limit = req.get("max_completion_tokens", req.get("max_tokens"))
        body.update(input=req["messages"], stream=True, reasoning={"summary": "auto"},
                    **({"max_output_tokens": limit} if limit else {}), **({"extra_body": req["extra_body"]} if req.get("extra_body") else {}))
        t0, parts, final = time.time(), [], None
        for ev in client.responses.create(**body):
            kind = getattr(ev, "type", "")
            if kind == "response.output_text.delta":
                parts.append(ev.delta)
            elif kind in ("response.completed", "response.incomplete"):
                final = ev.response
            elif kind in ("response.failed", "error"):
                msg = getattr(getattr(getattr(ev, "response", None), "error", None), "message", None) or getattr(ev, "message", kind)
                raise openai.APIError(str(msg), _exceptions.httpx2.Request("POST", "responses"), body=None)
        if final is None:
            raise openai.APIError("stream ended without a final response", _exceptions.httpx2.Request("POST", "responses"), body=None)
        u = final.usage
        details = getattr(u, "output_tokens_details", None) if u else None
        reason = getattr(getattr(final, "incomplete_details", None), "reason", None)
        finish = "length" if reason == "max_output_tokens" else "stop" if final.status == "completed" else (reason or final.status)
        return Completion("".join(parts), (u.input_tokens or 0) if u else 0, (u.output_tokens or 0) if u else 0,
                          (getattr(details, "reasoning_tokens", 0) or 0) if details else 0, finish_reason=finish,
                          latency=time.time() - t0)


def _replica(messages: list[dict], n: int) -> int:
    """Replica for a request: fixed by the content of its first message."""
    if n == 1 or not messages:
        return 0
    content = messages[0].get("content")
    return int(hashlib.sha256(str(content).encode()).hexdigest()[:8], 16) % n


def _usage(u) -> tuple[int, int, int]:
    if u is None:
        return 0, 0, 0
    details = getattr(u, "completion_tokens_details", None)
    return u.prompt_tokens or 0, u.completion_tokens or 0, getattr(details, "reasoning_tokens", 0) or 0

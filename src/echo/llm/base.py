from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Protocol


@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    finish_reason: str = ""
    latency: float = 0.0
    cached: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class ChatModel(Protocol):
    name: str

    def chat(self, messages: list[dict], *, key: str) -> Completion:
        """`key` identifies the call within an experiment (session, agent, turn): repeated sessions are distinct
        samples, and a rerun of the same session hits the cache."""


def answered(c: Completion) -> bool:
    """False for a reply that hit the output limit without any text (reasoning that never ended)."""
    return bool(c.text.strip()) or c.finish_reason != "length"


def resample(model: ChatModel, messages: list[dict], *, key: str, attempts: int = 3,
             ok: Callable[[Completion], bool] = answered) -> list[Completion]:
    """Samples until `ok`, at most `attempts` times; retries use the keys `<key>|retry<a>`. -> every sample."""
    out = []
    for a in range(attempts):
        out.append(model.chat(messages, key=key + (f"|retry{a}" if a else "")))
        if ok(out[-1]):
            break
    return out

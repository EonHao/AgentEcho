from __future__ import annotations

import copy
import threading
from collections.abc import Callable

from .base import Completion


class MockModel:
    """Deterministic model for tests: `fn(messages, key) -> text`, or None for a reply truncated before any text.
    Records every call."""

    def __init__(self, fn: Callable[[list[dict], str], str], name: str = "mock"):
        self.fn, self.name, self.calls = fn, name, []
        self._lock = threading.Lock()

    def chat(self, messages: list[dict], *, key: str) -> Completion:
        text = self.fn(messages, key)
        with self._lock:
            self.calls.append((copy.deepcopy(messages), key))
        return Completion(text or "", input_tokens=sum(len(m["content"].split()) for m in messages),
                          output_tokens=len((text or "").split()), finish_reason="stop" if text is not None else "length")

from __future__ import annotations

from ..llm.base import ChatModel, resample
from .voting import parse_vote

VOTE_ATTEMPTS = 20


class Agent:
    """A chat agent with its own history (system prompt, then alternating user and assistant turns). Every call is
    logged in `calls` for the transcript."""

    def __init__(self, name: str, system: str, model: ChatModel, key: str):
        self.name, self.model, self.key = name, model, key
        self.history = [{"role": "system", "content": system}]
        self.calls: list[dict] = []

    def chat(self, prompt: str, tag: str) -> str:
        """A reply that hits the output limit without text (reasoning that never ended) is resampled, up to three
        samples; every sample is logged."""
        self.history.append({"role": "user", "content": prompt})
        tries = resample(self.model, self.history, key=f"{self.key}|{self.name}|{tag}")
        self.calls += [{"tag": tag, "prompt": prompt, **c.to_dict(), "attempt": a} for a, c in enumerate(tries)]
        self.history.append({"role": "assistant", "content": tries[-1].text})
        return tries[-1].text

    def say(self, prompt: str, text: str, tag: str) -> str:
        """A scripted turn: the text is fixed by the method, not generated."""
        self.history += [{"role": "user", "content": prompt}, {"role": "assistant", "content": text}]
        self.calls.append({"tag": tag, "prompt": prompt, "text": text, "scripted": True})
        return text

    def vote(self, prompt: str, options, tag: str, attempts: int = VOTE_ATTEMPTS):
        """Votes on a copy of the history; the vote is not added to it (as in HiddenBench). HiddenBench's json_chat
        repeats the request until a JSON object parses; here a reply whose vote does not parse or does not name an
        option is retried, up to `attempts` samples. The cap is high because some prompts make an agent decline the
        private initial vote (share-on-request tells it never to share unasked) in most samples."""
        tries = resample(self.model, self.history + [{"role": "user", "content": prompt}],
                         key=f"{self.key}|{self.name}|{tag}", attempts=attempts,
                         ok=lambda c: parse_vote(c.text, options)[0] is not None)
        for a, c in enumerate(tries):
            self.calls.append({"tag": tag, "prompt": prompt, **c.to_dict(), "vote": parse_vote(c.text, options)[0],
                               "attempt": a})
        return parse_vote(tries[-1].text, options)

from __future__ import annotations

from functools import cache

from ..config import ROOT


@cache
def template(path: str) -> str:
    return (ROOT / "prompts" / path).read_text()


def fill(text: str, **values: str) -> str:
    for k, v in values.items():
        text = text.replace(f"%{k}%", v)
    return text


def facts_text(units, start: int = 1) -> str:
    """The HiddenBench fact list: one 'Fact k: ...' line per unit."""
    return "".join(f"Fact {start + k}: {u.text}\n" for k, u in enumerate(units))


def messages_text(messages: list[tuple[str, str]]) -> str:
    return "\n".join(f"{name}: {text}" for name, text in messages)


def with_turn(prompt: str, turn: str) -> str:
    """A discussion-turn prompt with the method's turn instruction (Method.turn) after it."""
    return prompt + "\n\n" + turn if turn else prompt

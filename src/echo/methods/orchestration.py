from __future__ import annotations

from ..harness.prompts import fill, messages_text, template
from .base import LLMParticipant, Method


class _Speaker(LLMParticipant):
    def __init__(self, name, system_file, turn_file, ctx):
        super().__init__(name, fill(template(system_file), description=ctx.setup.task.description), ctx)
        self.turn = template(turn_file)

    def speak(self, ctx, said):
        prompt = fill(self.turn, round=str(ctx.round + 1), messages=messages_text(said) or "(none)")
        return self.agent.chat(prompt, f"r{ctx.round}")


class Secretary(Method):
    """A non-voting secretary summarizes the disclosed information after every round (Li et al., 2026a)."""
    name = "secretary"

    def participants(self, ctx):
        return [_Speaker("Secretary", "baselines/secretary_system.txt", "baselines/secretary_turn.txt", ctx)]


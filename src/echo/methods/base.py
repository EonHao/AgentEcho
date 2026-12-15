"""Method hooks. A method implements only the hooks it needs; the defaults reproduce the plain HiddenBench run."""
from __future__ import annotations

from ..harness.agent import Agent


class Method:
    name = "default"

    def setup(self, ctx) -> None:
        """Called once before the initial votes."""

    def information(self, ctx, i: int) -> str | None:
        """Replaces the fact list in agent i's system prompt."""
        return None

    def system(self, ctx, i: int, text: str) -> str:
        """Final edit of agent i's system prompt."""
        return text

    def extra(self, ctx, i: int) -> str:
        """Text for the %extra% slot of agent i's system prompt and later-round prompts."""
        return ""

    def turn(self, ctx, i: int) -> str:
        """An instruction appended to every discussion-turn prompt of agent i (not to its system prompt or votes)."""
        return ""

    def first_round_message(self, ctx, i: int) -> str | None:
        """A scripted round-1 message for agent i instead of a generated one."""
        return None

    def should_speak(self, ctx, i: int) -> bool:
        return True

    def visible(self, ctx, i: int, messages: list[tuple[str, str]]) -> list[tuple[str, str]]:
        """The messages agent i sees before it speaks."""
        return messages

    def broadcast(self, ctx, i: int, text: str) -> str | None:
        """What the other agents see of agent i's message; None if nothing reaches them."""
        return text

    def participants(self, ctx) -> list[Participant]:
        """Non-voting participants: 'first' ones speak at the start of every round, 'last' ones after the agents."""
        return []


class Participant:
    position = "last"

    def __init__(self, name: str):
        self.name = name
        self.calls: list[dict] = []

    def speak(self, ctx, said: list[tuple[str, str]]) -> str | None:
        raise NotImplementedError


class LLMParticipant(Participant):
    """A participant run by the same model, with its own history."""

    def __init__(self, name: str, system: str, ctx):
        super().__init__(name)
        self.agent = Agent(name, system, ctx.model, ctx.key)
        self.calls = self.agent.calls


def disclosure(units) -> str:
    if not units:
        return "I have no information that the others lack."
    return "I have the following information:\n" + "\n".join(f"- {u.text}" for u in units)


class Unlimited(Method):
    """Ablation: any method without HiddenBench's length instruction ("Keep your response concise...")."""
    SENTENCE = "Keep your response concise\u2014just one or two sentences. "

    def __init__(self, inner: Method):
        self.inner, self.name = inner, f"{inner.name}_unlimited"

    def __getattr__(self, attr):
        return getattr(self.inner, attr)

    def setup(self, ctx):
        self.inner.setup(ctx)

    def system(self, ctx, i, text):
        return self.inner.system(ctx, i, text).replace(self.SENTENCE, "")

    def information(self, ctx, i):
        return self.inner.information(ctx, i)

    def extra(self, ctx, i):
        return self.inner.extra(ctx, i)

    def turn(self, ctx, i):
        return self.inner.turn(ctx, i)

    def first_round_message(self, ctx, i):
        return self.inner.first_round_message(ctx, i)

    def should_speak(self, ctx, i):
        return self.inner.should_speak(ctx, i)

    def visible(self, ctx, i, messages):
        return self.inner.visible(ctx, i, messages)

    def broadcast(self, ctx, i, text):
        return self.inner.broadcast(ctx, i, text)

    def participants(self, ctx):
        return self.inner.participants(ctx)

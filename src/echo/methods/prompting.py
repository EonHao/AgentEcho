from __future__ import annotations

import re

from ..harness.prompts import template
from .base import Method


class PromptMethod(Method):
    """A fixed instruction in every agent's %extra% slot (Li et al., 2026a)."""

    def __init__(self, name: str, prompt_file: str):
        self.name, self.text = name, template(prompt_file)

    def extra(self, ctx, i):
        return self.text


class ShareAll(PromptMethod):
    def __init__(self):
        super().__init__("share_all", "baselines/share_all.txt")


class InformingAsymmetry(PromptMethod):
    def __init__(self):
        super().__init__("informing_asymmetry", "baselines/informing_asymmetry.txt")


class TheoryOfMind(PromptMethod):
    """The explicit belief state of Li et al. (2023b): each turn the agent updates a textual belief state, kept in its
    own history, and then writes its message. Only the text after the last "Message:" label is broadcast; a reply
    without the label is broadcast whole and counted in `ctx.state["tom_unlabelled"]`."""
    _LABEL = re.compile(r"[*_#\s]*message[*_\s]*:[*_\s]*", re.I)

    def __init__(self):
        super().__init__("tom", "baselines/tom.txt")

    def broadcast(self, ctx, i, text):
        parts = self._LABEL.split(text)
        if len(parts) == 1:
            ctx.state["tom_unlabelled"] = ctx.state.get("tom_unlabelled", 0) + 1
            return text.strip()
        return parts[-1].strip().strip("*_").strip()

from __future__ import annotations

from .base import Method, disclosure
from .prompting import PromptMethod


class RevealAll(Method):
    """Every agent discloses all its facts in round 1 (Li et al., 2026a)."""
    name = "reveal_all"

    def first_round_message(self, ctx, i):
        return disclosure(ctx.setup.holdings[i])


class RevealUnique(Method):
    """Ablation (holdings or history): Reveal-All with global de-duplication. In round 1 each agent discloses, in the
    order of its holdings, the units that no earlier round-1 message has disclosed (a unit is identified by its
    fingerprint). The rule reads only the transcript, not the recipients' holdings, so every shared unit is conveyed
    once (by its first holder to speak) instead of N times (Reveal-All) or never (Reveal-Missing)."""
    name = "reveal_unique"

    def first_round_message(self, ctx, i):
        from .backchannel import fingerprint
        seen = ctx.state.setdefault("disclosed", [])  # hex fingerprints; the state is stored with the result as JSON
        units = [u for u in ctx.setup.holdings[i] if fingerprint(u.text).hex() not in seen]
        seen += [fingerprint(u.text).hex() for u in units]
        return disclosure(units)


class ShareOnRequest(PromptMethod):
    """Agents share a fact only when someone asks for it (Peng et al., 2026)."""

    def __init__(self):
        super().__init__("share_on_request", "baselines/share_on_request.txt")

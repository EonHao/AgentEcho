"""The back-channel (Section 3.3). Before the first turn every recipient broadcasts the 8-byte fingerprints of the
units it holds; each agent's missing set holds its units that some recipient lacks, and filtering relays only those.
In a discussion every agent is a recipient of every other agent. For reworded holdings, whose fingerprints never
match, the list form plays the same role."""
from __future__ import annotations

import hashlib

from ..harness.prompts import facts_text, fill, template
from .base import Method, disclosure

FINGERPRINT_BYTES = 8
LIST_WORDS = 45  # the budget of the orchestrator-worker summaries


def fingerprint(text: str) -> bytes:
    return hashlib.sha256(text.strip().encode()).digest()[:FINGERPRINT_BYTES]


def missing_sets(holdings) -> list[list]:
    """M_i = {u in U_i : phi(u) not in Phi_j for some j != i}."""
    prints = [{fingerprint(u.text) for u in units} for units in holdings]
    return [[u for u in units if any(fingerprint(u.text) not in prints[j] for j in range(len(holdings)) if j != i)]
            for i, units in enumerate(holdings)]


class BackChannel(Method):
    def setup(self, ctx):
        holdings = ctx.setup.holdings
        ctx.state["missing"] = [[u.id for u in m] for m in missing_sets(holdings)]
        ctx.state["broadcast_bytes"] = FINGERPRINT_BYTES * sum(len(h) for h in holdings)

    def _missing(self, ctx, i):
        ids = set(ctx.state["missing"][i])
        return [u for u in ctx.setup.holdings[i] if u.id in ids]


class RevealMissing(BackChannel):
    """Filtering in a discussion: in round 1 each agent discloses the units of its missing set that no earlier
    speaker has disclosed. With `random=True` (ablation: selection, not volume) each agent discloses as many units as
    filtering would, drawn at random from everything it holds."""

    def __init__(self, random: bool = False):
        self.random = random
        self.name = "reveal_missing_random" if random else "reveal_missing"

    def first_round_message(self, ctx, i):
        sent = ctx.state.setdefault("disclosed", [])
        units = [u for u in self._missing(ctx, i) if fingerprint(u.text).hex() not in sent]
        sent += [fingerprint(u.text).hex() for u in units]
        if self.random:
            units = ctx.rng.sample(list(ctx.setup.holdings[i]), len(units))
        return disclosure(units)


class ListBackChannel(Method):
    """The list form, for holdings that are worded differently across agents: before the first turn each agent
    writes a short list of what it holds (one item per line, kept whole up to LIST_WORDS words), and every agent's
    fact list is followed by the others' lists."""
    name = "backchannel_list"

    def setup(self, ctx):
        prompt = template("baselines/list_holdings.txt")
        lists = []
        for i, units in enumerate(ctx.setup.holdings):
            c = ctx.model.chat([{"role": "user", "content": fill(prompt, information=facts_text(units))}],
                               key=f"{ctx.key}|{ctx.setup.names[i]}|list")
            ctx.calls.append({"tag": f"list|{ctx.setup.names[i]}", **c.to_dict()})
            lists.append(_first_words(c.text, LIST_WORDS))
        ctx.state["lists"] = lists
        ctx.state["broadcast_bytes"] = sum(len(x.encode()) for x in lists)

    def information(self, ctx, i):
        others = "".join(f"{ctx.setup.names[j]}:\n{x}\n" for j, x in enumerate(ctx.state["lists"]) if j != i)
        return facts_text(ctx.setup.holdings[i]) + "\nThe other people have listed what they hold:\n" + others


def _first_words(text: str, budget: int) -> str:
    """Whole lines while they fit in `budget` words; a first line longer than the budget is cut."""
    kept, used = [], 0
    for line in (x.strip() for x in text.strip().splitlines() if x.strip()):
        n = len(line.split())
        if used + n > budget:
            if not kept:
                kept.append(" ".join(line.split()[:budget]))
            break
        kept.append(line)
        used += n
    return "\n".join(kept)

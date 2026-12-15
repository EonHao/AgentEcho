from __future__ import annotations

import json
import re
from collections import Counter

_OBJECT = re.compile(r"\{.*\}", re.S)
_VOTE = re.compile(r'"vote"\s*:\s*"([^"]*)"')
_RATIONALE = re.compile(r'"rationale"\s*:\s*"((?:[^"\\]|\\.)*)"', re.S)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().strip(".\"'").lower())


def match_option(vote, options) -> str | None:
    if not isinstance(vote, str) or not _norm(vote):
        return None
    v = _norm(vote)
    exact = [o for o in options if _norm(o) == v]
    if exact:
        return exact[0]
    near = [o for o in options if _has_words(v, _norm(o)) or _has_words(_norm(o), v)]
    return near[0] if len(near) == 1 else None


def _has_words(text: str, part: str) -> bool:
    """`part` occurs in `text` as whole words ("a" is in "candidate a", not in "candidate b")."""
    return re.search(rf"(?<!\w){re.escape(part)}(?!\w)", text) is not None


def parse_vote(text: str, options) -> tuple[str | None, str | None, str | None]:
    """-> (matched option, raw vote string, rationale). Accepts the JSON object anywhere in the text, inside code
    fences or after reasoning; falls back to the "vote" field alone when the object is not valid JSON."""
    raw = rationale = None
    m = _OBJECT.search(text or "")
    if m:
        try:
            obj = json.loads(m.group(0), strict=False)  # models put raw newlines inside strings
            raw, rationale = obj.get("vote"), obj.get("rationale")
        except (json.JSONDecodeError, AttributeError):
            pass
    if raw is None and (m := _VOTE.search(text or "")):
        raw = m.group(1)
        r = _RATIONALE.search(text or "")
        rationale = r.group(1) if r else None
    raw = raw if isinstance(raw, str) else None
    return match_option(raw, options), raw, rationale if isinstance(rationale, str) else None


def majority(votes: list[str | None]) -> tuple[str | None, bool]:
    """Most frequent valid vote, ties broken by first occurrence as in HiddenBench; -> (winner, tied)."""
    counts = Counter(v for v in votes if v is not None)
    if not counts:
        return None, False
    best = max(counts.values())
    winners = [v for v in counts if counts[v] == best]
    return winners[0], len(winners) > 1

"""One agent with a given set of facts votes once: the common-knowledge option (shared facts only), the
full-information reference (all facts), or an agent alone (its own facts)."""
from __future__ import annotations

from ..llm.base import ChatModel
from .agent import Agent
from .discussion import NO_DISCUSSION
from .prompts import facts_text, fill, template


def run_single(task, units, options, model: ChatModel, *, key: str) -> dict:
    agent = Agent("Person 1", fill(template("hiddenbench/system_prompt.txt"), description=task.description,
                                   information=facts_text(units), extra=""), model, key)
    vote, raw, rationale = agent.vote(fill(template("hiddenbench/first_vote_prompt.txt"),
                                           group_discussion=NO_DISCUSSION, possible_answers=", ".join(options)),
                                      options, "vote")
    return {"vote": vote, "raw_vote": raw, "rationale": rationale, "correct": vote == task.answer,
            "calls": agent.calls}

"""The decider's prompt as token segments, and the KV channel (full, int4, KVComm).

The pasted text of worker i's message is `Person i: <label>` followed by one `- <unit>` line per unit. The decider's
prompt splits into the header (everything before the messages, which is public: the chat-template prefix and the
task), one span per message, and the tail (the decider's own facts and the vote instruction). Each segment is
tokenized on its own, and the concatenation of the segments is the prompt in both channels: in the text channel it is
one forward pass, in the KV channel each worker prefills its own span (attending to the header and itself) and relays
its KV. With one worker the two give the same decider logits; with several, the KV channel differs only in that a
worker never attends to another worker's span.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import DynamicCache

from ..llm.base import Completion
from .hf import HFModel
from .kvcomm import select_layers
from .relay import assemble_decider_cache, build_relay, prefill_worker

MARK = "\u0001MESSAGES\u0001"
PROTOCOLS = ("kv_full", "kv_int4", "kvcomm")


@dataclass
class Segments:
    header: list[int]
    spans: list[tuple[list[int], list[list[int]]]]  # (label ids, ids per unit line) per sending worker
    tail: list[int]

    @property
    def ids(self) -> list[int]:
        return self.header + [t for label, units in self.spans for t in label + [x for u in units for x in u]] + self.tail


def decider_segments(model: HFModel, system: str, user_template: str, messages) -> Segments:
    """messages: (speaker, label text, unit texts) per sending worker; `user_template` holds %group_discussion%."""
    rendered = model.render([{"role": "system", "content": system},
                             {"role": "user", "content": user_template.replace("%group_discussion%", MARK)}])
    if rendered.count(MARK) != 1:
        raise ValueError("the chat template altered or duplicated the message marker")
    pre, post = rendered.split(MARK)
    spans = [(model.enc(f"{speaker}: {label}"), [model.enc(f"- {u}\n") for u in units])
             for speaker, label, units in messages]
    if spans and post.startswith("\n"):  # the last unit line already ends the messages
        post = post[1:]
    return Segments(model.enc(pre), spans, model.enc(post))


def pasted_text(messages) -> str:
    """The text-channel discussion for the same messages (equal to the concatenated spans)."""
    return "".join(f"{speaker}: {label}" + "".join(f"- {u}\n" for u in units) for speaker, label, units in messages)[:-1]


def run_kv(model: HFModel, segs: Segments, protocol: str, *, key: str, layers_rank=None,
           ratio: float | None = None) -> tuple[Completion, dict]:
    """Prefills every worker span, relays it under `protocol`, and samples the decider's reply."""
    if protocol not in PROTOCOLS:
        raise KeyError(protocol)
    lm = model.lm
    with model.lock:
        header, offset, states = torch.tensor(segs.header), len(segs.header), []
        for label, units in segs.spans:
            st = prefill_worker(lm, header, torch.tensor(label + [t for u in units for t in u]), offset, len(label),
                                [len(u) for u in units])
            states.append(st)
            offset = int(st.positions.max()) + 1
        layers = select_layers(layers_rank, ratio) if protocol == "kvcomm" else None
        fidelity = "int4" if protocol == "kv_int4" else "bf16"
        relays = [build_relay(lm, st, range(len(st.units)), layers=layers, fidelity=fidelity, decider_start=offset)
                  for st in states]
        if relays:
            cache, pos, allow = assemble_decider_cache(lm, states[0], relays)
        else:
            cache = DynamicCache()
            _, pos, allow = lm.forward(header, torch.arange(offset), cache, torch.empty(0, dtype=torch.long),
                                       [None] * lm.n_layers, logits_last=0)
            allow = [torch.ones(offset, dtype=torch.bool)] * lm.n_layers
        out = model.complete(cache, pos, allow, segs.tail, offset, key=key)
    return out, {"bytes": sum(r.nbytes for r in relays), "relays": [r.detail for r in relays], "layers": layers,
                 "decider_start": offset}

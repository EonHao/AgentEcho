"""Worker states, relay messages and decider cache assembly.

Sequence layout, all positions absolute and unique:
    [header: decider prompt up to the messages] [worker 1 span] ... [worker N-1 span] [decider tail]
The header is the public part of the decider's prompt (chat-template prefix and task, no facts); every worker can
compute it, and the decider computes it itself (no bytes). Each worker computes its span
attending to the header and its own span only, at positions after the earlier spans. A relay transmits, per layer,
the KV of a subset of span slots, optionally quantized; slots not transmitted at a layer are zero-filled and masked
out at that layer, so per-layer subsets are exact.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from transformers import DynamicCache

from .hf import TextLM
from .quant import dequantize, quantize


@dataclass
class WorkerState:
    positions: torch.Tensor          # [S] absolute positions of all slots (header + span)
    keys: list[torch.Tensor]         # per KV layer [1, H, S, D]
    values: list[torch.Tensor]
    header_n: int                    # the first header_n slots are the header
    label: tuple[int, int]           # slot range of the span label ("Person i: ...")
    units: list[tuple[int, int]]     # slot range of each unit
    extra: list[tuple[int, int]] = field(default_factory=list)  # further slots relayed whole (the LatentMAS chain)


@dataclass
class RelayMessage:
    slot_idx: torch.Tensor           # [M] indices into the worker's slots (union over layers)
    positions: torch.Tensor          # [M]
    keys: list[torch.Tensor]         # per layer [1, H, M, D], dequantized, zeros where not sent
    values: list[torch.Tensor]
    allow: list[torch.Tensor]        # per layer [M] bool: transmitted at this layer
    nbytes: int
    detail: dict


def prefill_worker(lm: TextLM, header: torch.Tensor, span: torch.Tensor, offset: int, label_len: int,
                   unit_lens: Sequence[int]) -> WorkerState:
    """Runs the worker over header + its span; the span starts at absolute position `offset`."""
    h, n = header.numel(), span.numel()
    if label_len + sum(unit_lens) != n:
        raise ValueError("span length must equal label + units")
    cache = DynamicCache()
    _, pos, _ = lm.forward(torch.cat([header, span]), torch.cat([torch.arange(h), torch.arange(offset, offset + n)]),
                           cache, torch.empty(0, dtype=torch.long), None, logits_last=0)
    units, s = [], h + label_len
    for L in unit_lens:
        units.append((s, s + L))
        s += L
    return WorkerState(pos.cpu(), [l.keys for l in cache.layers], [l.values for l in cache.layers], h,
                       (h, h + label_len), units)


def build_relay(lm: TextLM, st: WorkerState, units: Sequence[int], *, layers: Sequence[int] | None = None,
                fidelity: str = "bf16", decider_start: int | None = None) -> RelayMessage:
    """Sends the label, the chosen units and any latent slots, at the chosen layers (None = all) and fidelity.
    On sliding layers only slots within one window of `decider_start` are sent; older ones can never be attended."""
    base = list(range(*st.label)) + [s for u in sorted(set(units)) for s in range(*st.units[u])] + \
        [s for a, b in st.extra for s in range(a, b)]
    base_t = torch.tensor(sorted(set(base)), dtype=torch.long)
    chosen = set(range(lm.n_layers)) if layers is None else set(layers)
    per_layer = []
    for l in range(lm.n_layers):
        idx = base_t if l in chosen else torch.empty(0, dtype=torch.long)
        if lm.is_sliding[l] and decider_start is not None and idx.numel():
            idx = idx[st.positions[idx] > decider_start - lm.window]
        per_layer.append(idx)
    union = torch.unique(torch.cat(per_layer)) if any(t.numel() for t in per_layer) else torch.empty(0, dtype=torch.long)
    M, where = union.numel(), {int(s): i for i, s in enumerate(union.tolist())}
    keys, values, allow, payload = [], [], [], 0
    for l in range(lm.n_layers):
        K, V = st.keys[l], st.values[l]
        k_out, v_out = K.new_zeros(1, K.shape[1], M, K.shape[3]), V.new_zeros(1, V.shape[1], M, V.shape[3])
        a = torch.zeros(M, dtype=torch.bool)
        idx = per_layer[l]
        if idx.numel():
            col = torch.tensor([where[int(s)] for s in idx.tolist()], dtype=torch.long)
            kq, vq = quantize(K[:, :, idx.to(K.device), :], fidelity), quantize(V[:, :, idx.to(V.device), :], fidelity)
            payload += kq.nbytes + vq.nbytes
            k_out[:, :, col.to(K.device), :] = dequantize(kq, K.dtype).to(K.device)
            v_out[:, :, col.to(V.device), :] = dequantize(vq, V.dtype).to(V.device)
            a[col] = True
        keys.append(k_out)
        values.append(v_out)
        allow.append(a)
    # index overhead: (start, length) int32 pairs for the runs of the union, plus a per-layer bitmap when the layers
    # do not all carry the same slots
    slots = union.tolist()
    runs = sum(1 for i, s in enumerate(slots) if i == 0 or s != slots[i - 1] + 1)
    distinct = len({tuple(t.tolist()) for t in per_layer if t.numel()})
    index = runs * 8 + (0 if distinct <= 1 else (lm.n_layers * M + 7) // 8)
    return RelayMessage(union, st.positions[union] if M else torch.empty(0, dtype=torch.long), keys, values, allow,
                        payload + index, {"payload": payload, "index": index, "slots": M, "fidelity": fidelity,
                                          "layers": sorted(chosen)})


def assemble_decider_cache(lm: TextLM, header_state: WorkerState, relays: Sequence[RelayMessage]):
    """Decider cache = header slots (public, identical in every worker state) + every relay's slots.
    -> (cache, slot positions, per-layer allow-lists)."""
    h, cache, allow = header_state.header_n, DynamicCache(), []
    for l in range(lm.n_layers):
        ks, vs = [header_state.keys[l][:, :, :h, :]], [header_state.values[l][:, :, :h, :]]
        al = [torch.ones(h, dtype=torch.bool)]
        for r in relays:
            ks.append(r.keys[l].to(ks[0].device))
            vs.append(r.values[l].to(vs[0].device))
            al.append(r.allow[l])
        cache.update(torch.cat(ks, 2), torch.cat(vs, 2), l)
        allow.append(torch.cat(al))
    return cache, torch.cat([header_state.positions[:h]] + [r.positions for r in relays]), allow

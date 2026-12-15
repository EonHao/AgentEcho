"""KVComm (Shi et al., ICLR 2026): selective layer sharing.

Layer importance (eq. 1): with every worker layer relayed, the mean over query heads and decider prompt queries of the
attention mass on the worker's slots. Calibration averages it over calibration episodes, min-max normalizes it, mixes
it with a min-max normalized Gaussian prior over layer index (mu = (L - 1) / 2, sigma = 10) with weight alpha = 1, and
keeps the top ceil(r L) layers (the paper's count; the released code floors). As in the old project: exact per-layer
masks, no forced layer 0, and calibration on tasks outside the evaluated fold (8 single-worker episodes) instead of
test item 0. Under cross-layer KV sharing (Gemma 3n/4 E-series), a KV layer's importance sums the attention of every
decoder layer that reads it, since relaying that KV layer serves all of them; the shared layers therefore rank high.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from .hf import TextLM
from .relay import WorkerState, assemble_decider_cache, build_relay

ALPHA, SIGMA, CALIBRATION_ITEMS = 1.0, 10.0, 8


@torch.no_grad()
def layer_importance(lm: TextLM, st: WorkerState, tail: Sequence[int], start: int) -> torch.Tensor:
    """[n_layers] attention mass of the decider prompt tail on one fully relayed worker's slots."""
    relay = build_relay(lm, st, range(len(st.units)), decider_start=start)
    cache, pos, allow = assemble_decider_cache(lm, st, [relay])
    h, M = st.header_n, relay.slot_idx.numel()
    red = lambda layer, a: (float(a[0, :, :, h:h + M].float().sum()), a.shape[1] * a.shape[2])
    with lm.capture_attention(reduce=red) as cap:
        lm.forward(torch.tensor(list(tail)), torch.arange(start, start + len(tail)), cache, pos, allow, logits_last=1)
    count = sum(n for _, n in cap[0])
    sums = torch.tensor([sum(s for i in lm.kv_consumers[l] for s, _ in cap[i]) for l in range(lm.n_layers)])
    return sums / max(count, 1)


def minmax(x: torch.Tensor) -> torch.Tensor:
    return (x - x.min()) / (x.max() - x.min() + 1e-9)


def ranking(importances: Sequence[torch.Tensor], alpha: float = ALPHA, sigma: float = SIGMA) -> list[int]:
    s = minmax(torch.stack(list(importances)).mean(0))
    L = s.numel()
    prior = minmax(torch.exp(-((torch.arange(L, dtype=torch.float) - 0.5 * (L - 1)) ** 2) / (2 * sigma ** 2)))
    return torch.argsort(alpha * s + (1 - alpha) * prior, descending=True).tolist()


def select_layers(rank: Sequence[int], ratio: float) -> list[int]:
    return sorted(rank[: max(1, math.ceil(ratio * len(rank)))])

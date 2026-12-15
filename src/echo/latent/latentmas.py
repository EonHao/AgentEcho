"""LatentMAS (Zou et al., ICML 2026), following the released code (Gen-Verse/LatentMAS, models.py and
methods/latent_mas.py).

The agents form a chain over one cache. Each worker reads its own chat-templated prompt (its role prompt: here the
summary worker's prompt with its facts) after the cache of the workers before it, then runs m latent steps from the
assistant position: the last final-norm hidden state is mapped by W_a (identity by default; the ridge solution with
lambda = 1e-5 when `realign`), rescaled to the mean norm of the input-embedding rows and fed back as the next input.
The decider, LatentMAS's judger, reads its own prompt after the whole chain and decodes. Positions are contiguous;
only the first prompt keeps its BOS. The decider receives the whole cache (all layers, bf16; on sliding-window layers
only the slots it can attend), which is the forward cost; `chain_bytes` adds the caches handed from worker to worker.
m is a parameter (40 by default, the setting of the OBF reproduction); realign is off, as in the released code
(both models tie their embeddings, so W_a is close to the identity).
"""
from __future__ import annotations

import torch
from transformers import DynamicCache

from .hf import HFModel, TextLM
from .relay import WorkerState, assemble_decider_cache, build_relay

STEPS, REALIGN = 40, False


class Realigner:
    def __init__(self, lm: TextLM, realign: bool = REALIGN, chunk: int = 16384):
        self.tau, self.W = lm.mean_input_embedding_norm(), None
        if realign:
            Wout, Win = lm.model.get_output_embeddings().weight, lm.embed.weight
            d = Wout.shape[1]
            G = torch.zeros(d, d, dtype=torch.float32, device=Wout.device)
            B = torch.zeros(d, d, dtype=torch.float32, device=Wout.device)
            for s in range(0, Wout.shape[0], chunk):
                wo, wi = Wout[s:s + chunk].float(), (Win[s:s + chunk].float() * lm.embed_scale()).to(Wout.device)
                G += wo.T @ wo
                B += wo.T @ wi
            self.W = torch.linalg.solve(G + 1e-5 * torch.eye(d, device=G.device), B)

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        e = h.float() if self.W is None else h.float() @ self.W.to(h.device)
        return e * self.tau / max(float(e.norm()), 1e-6)


def _cache_bytes(lm: TextLM, cache: DynamicCache, positions: torch.Tensor, start: int) -> int:
    """bf16 bytes of the cache a reader starting at `start` needs."""
    total = 0
    for l, layer in enumerate(cache.layers):
        n = int((positions > start - lm.window).sum()) if lm.is_sliding[l] else positions.numel()
        total += 2 * n * layer.keys.shape[1] * layer.keys.shape[3] * 2
    return total


@torch.no_grad()
def run_latentmas(model: HFModel, workers: list[list[dict]], decider: list[dict], *, m: int = STEPS, key: str):
    """workers: each worker's chat (system and user turn), in chain order; decider: the decider's chat."""
    lm, bos = model.lm, getattr(model.tok, "bos_token_id", None)

    def ids(chat, first):
        x = model.enc(model.render(chat))
        return x[1:] if not first and x and x[0] == bos else x

    with model.lock:
        if getattr(model, "_realigner", None) is None:
            model._realigner = Realigner(lm)
        realign = model._realigner
        cache, pos, nxt, chain = DynamicCache(), torch.empty(0, dtype=torch.long), 0, 0
        for i, chat in enumerate(workers):
            x = ids(chat, i == 0)
            chain += _cache_bytes(lm, cache, pos, nxt) if i else 0
            o, pos, _ = lm.forward(torch.tensor(x), torch.arange(nxt, nxt + len(x)), cache, pos, None, logits_last=0,
                                   want_hidden=True)
            h, nxt = o.hidden[0, -1], nxt + len(x)
            for _ in range(m):
                o, pos, _ = lm.forward(None, torch.tensor([nxt]), cache, pos, None, logits_last=0, want_hidden=True,
                                       embeds=realign(h).view(1, -1))
                h, nxt = o.hidden[0, -1], nxt + 1
        allow, nbytes = None, 0
        if workers:
            st = WorkerState(pos.cpu(), [l.keys for l in cache.layers], [l.values for l in cache.layers], 0, (0, 0), [],
                             extra=[(0, pos.numel())])
            relay = build_relay(lm, st, [], decider_start=nxt)
            cache, pos, allow = assemble_decider_cache(lm, st, [relay])
            nbytes = relay.nbytes
        out = model.complete(cache, pos, allow, ids(decider, not workers), nxt, key=key)
    return out, {"bytes": nbytes, "chain_bytes": chain + nbytes, "m": m, "workers": len(workers), "slots": nxt}

"""AgentPrune (Zhang et al., ICLR 2025). Training follows the authors' code (github.com/yanweiyue/AgentPrune,
graph.py and train_mmlu.py): one logit per candidate edge (sigmoid(0) = 0.5 at the start), a Bernoulli graph
sampled every round of a session (temporal edges from the second round), REINFORCE on the session's utility with Adam
(lr 0.1), batches of 4, 10 iterations, and update_masks every 5 iterations, which drops the active edges with the
lowest logits. The low-rank term of the paper is not in the code and is not used.

Evaluation uses the fixed pruned graph G^sub, as the paper states (Section 3.3, Appendix D: "The fixed topology
G^sub is then employed for ... the remaining queries"); the authors' evaluation script keeps sampling the surviving
edges with p = sigmoid(logit).

Mapping onto the HiddenBench discussion: an agent sees the current-round message of every agent that spoke before it
(spatial edge) and the previous-round message of every agent that speaks after it (temporal edge). These are the
candidates, a subset of the authors' all-pairs candidates: the fixed speaking order rules out the other spatial
direction, and each agent's own history already carries its own and the earlier speakers' previous messages. The
unpruned graph is therefore the default discussion. The final votes are not pruned, as the decision node in the
authors' code is always connected to every agent. The utility is the share of agents voting correctly (the paper's
primary metric here) rather than a single answer's 0/1 correctness. update_masks drops round(active * rate) edges; the
code's floor of one edge per call is not applied, since on the three-edge graphs of three-agent tasks it would remove
two of three edges per kind instead of the intended (1 - 0.25)^2 share kept.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import ROOT
from .base import Method

LR, BATCH, ITERATIONS, PRUNE_EVERY, PRUNE_RATE = 0.1, 4, 10, 5, 0.25  # run_mmlu.py / run_gsm8k.py defaults
ARTIFACTS = ROOT / "results" / "calibration" / "agentprune"
KINDS = ("spatial", "temporal")


def candidate_edges(n: int) -> dict[str, list[tuple[int, int]]]:
    """(sender, receiver) positions: spatial from earlier to later speakers, temporal from later to earlier."""
    return {"spatial": [(j, i) for i in range(n) for j in range(i)],
            "temporal": [(j, i) for i in range(n) for j in range(i + 1, n)]}


class Graph:
    def __init__(self, n: int):
        self.n, self.edges = n, candidate_edges(n)
        self.logits = {k: np.zeros(len(e)) for k, e in self.edges.items()}  # sigmoid(0) = 0.5, the code's default
        self.masks = {k: np.ones(len(e), bool) for k, e in self.edges.items()}
        self._adam = {k: (np.zeros(len(e)), np.zeros(len(e))) for k, e in self.edges.items()}
        self._steps = 0

    def probs(self, kind: str) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logits[kind]))

    def sample(self, rounds: int, rng: np.random.Generator):
        """Per round, each active spatial edge (and from round 2 each active temporal edge) is kept with probability
        sigmoid(logit). Returns the edges present per round and the gradient of the log-likelihood of the sample."""
        present, grad = [], {k: np.zeros(len(e)) for k, e in self.edges.items()}
        for r in range(rounds):
            kept = set()
            for kind in KINDS if r > 0 else ("spatial",):
                p = self.probs(kind)
                x = (rng.random(len(p)) < p) & self.masks[kind]
                grad[kind] += np.where(self.masks[kind], x - p, 0.0)
                kept |= {e for e, on in zip(self.edges[kind], x) if on}
            present.append(kept)
        return present, grad

    def step(self, samples: list[tuple[float, dict]], lr: float = LR) -> None:
        """loss = -mean(utility * log p(graph)); one Adam step with torch defaults (0.9, 0.999, 1e-8)."""
        self._steps += 1
        for kind in KINDS:
            g = -np.mean([u * grad[kind] for u, grad in samples], axis=0)
            m, v = self._adam[kind]
            m[:] = 0.9 * m + 0.1 * g
            v[:] = 0.999 * v + 0.001 * g * g
            self.logits[kind] -= lr * (m / (1 - 0.9 ** self._steps)) / (np.sqrt(v / (1 - 0.999 ** self._steps)) + 1e-8)

    def prune(self, rate: float = PRUNE_RATE) -> None:
        """update_masks: drop round(active * rate) active edges, at least one, with the lowest logits."""
        for kind in KINDS:
            active = np.flatnonzero(self.masks[kind])
            if len(active) == 0:
                continue
            k = int(np.round(len(active) * rate))
            self.masks[kind][active[np.argsort(self.logits[kind][active], kind="stable")[:k]]] = False

    def kept(self) -> set[tuple[int, int]]:
        return {e for kind in KINDS for e, on in zip(self.edges[kind], self.masks[kind]) if on}

    def to_dict(self) -> dict:
        return {"n": self.n, "logits": {k: v.tolist() for k, v in self.logits.items()},
                "masks": {k: v.tolist() for k, v in self.masks.items()}}

    @classmethod
    def from_dict(cls, d: dict) -> Graph:
        g = cls(d["n"])
        g.logits = {k: np.array(v, float) for k, v in d["logits"].items()}
        g.masks = {k: np.array(v, bool) for k, v in d["masks"].items()}
        return g


def artifact_path(model: str, n: int, fold: int) -> Path:
    return ARTIFACTS / model / f"n{n}_fold{fold}.json"


class AgentPrune(Method):
    """Evaluation uses the pruned graph trained without the task's fold; training (`sample=True`) samples a graph
    every round and records the gradient of the session's log-likelihood in `self.grad`."""
    name = "agentprune"

    def __init__(self, graph: Graph | None = None, sample: bool = False, seed: int = 0):
        self.graph, self.sample, self.seed, self.grad = graph, sample, seed, None

    def setup(self, ctx):
        if self.graph is None:
            art = json.loads(artifact_path(ctx.model.name, ctx.setup.n, ctx.setup.task.fold).read_text())
            if art["rounds"] != ctx.rounds:
                raise ValueError(f"AgentPrune graph trained with {art['rounds']} rounds, evaluated with {ctx.rounds}")
            self.graph = Graph.from_dict(art["graph"])
        if self.sample:
            present, self.grad = self.graph.sample(ctx.rounds, np.random.default_rng(self.seed))
        else:
            present = [self.graph.kept()] * ctx.rounds
        self._present = present
        ctx.state["edges"] = [sorted(map(list, e)) for e in present]

    def visible(self, ctx, i, messages):
        pos = {name: k for k, name in enumerate(ctx.setup.names)}
        return [(name, t) for name, t in messages if name not in pos or (pos[name], i) in self._present[ctx.round]]

"""Reworded holdings for the fingerprints-or-lists ablation: every shared fact gets three rewordings with the same
content, and the agent at position p holds wording p mod 4 (0 is the original), so no two of four agents hold the
same text and fingerprints never match."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

from ..config import ROOT
from ..harness.prompts import fill, template
from ..llm.base import resample
from .schema import Setup, Task, Unit

REWORDINGS = ROOT / "data" / "derived" / "rewordings.json"
VARIANTS = 3


def rewordings_path(dataset: str = "hiddenbench"):
    if dataset == "bcp":
        from .browsecomp import REWORDINGS as BCP
        return BCP
    return REWORDINGS


def load_rewordings(dataset: str = "hiddenbench") -> dict[str, list[str]]:
    return json.loads(rewordings_path(dataset).read_text())


def reword(setup: Setup, rewordings: dict[str, list[str]]) -> Setup:
    holdings = tuple(tuple(Unit(u.id, ([u.text] + rewordings[u.id])[p % (VARIANTS + 1)], u.shared) if u.shared else u
                           for u in units) for p, units in enumerate(setup.holdings))
    return Setup(setup.task, holdings, setup.options, setup.names)


def build_rewordings(model, tasks: list[Task], workers: int = 16, attempts: int = 5, dataset: str = "hiddenbench",
                     prompt_name: str = "baselines/reword.txt") -> dict[str, list[str]]:
    path = rewordings_path(dataset)
    done = json.loads(path.read_text()) if path.exists() else {}
    prompt = template(prompt_name)

    def one(u: Unit):
        """A sample that is empty, filtered by the provider or repeats a wording is resampled, up to `attempts` times
        per variant. A unit that still has no three wordings is left out (None); rerun with another model for it."""
        out = []
        for v in range(VARIANTS):
            fresh = lambda c: c.finish_reason != "content_filter" and (t := " ".join(c.text.split())) and t != u.text \
                and t not in out
            avoid = "" if not out else " It must also differ from these wordings:\n" + "\n".join(f"- {x}" for x in out)
            tries = resample(model, [{"role": "user", "content": fill(prompt, fact=u.text, avoid=avoid)}],
                             key=f"reword|{u.id}|{v}", attempts=attempts, ok=fresh)
            if not fresh(tries[-1]):
                print(f"{u.id}: no new wording for variant {v} in {attempts} samples "
                      f"(last finish_reason {tries[-1].finish_reason})", flush=True)
                return u.id, None
            out.append(" ".join(tries[-1].text.split()))
        return u.id, out

    todo = [u for t in tasks for u in t.shared if u.id not in done]
    path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as ex:
        for i, (uid, out) in enumerate(ex.map(one, todo), 1):
            if out is not None:
                done[uid] = out
            if i % 50 == 0 or i == len(todo):
                path.write_text(json.dumps(done, indent=1, ensure_ascii=False))
    return done

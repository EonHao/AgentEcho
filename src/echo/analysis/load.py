from __future__ import annotations

import json
import warnings

from ..config import ROOT
from ..tasks.hiddenbench import CK_OPTIONS


def load_rows(experiment: str, model: str, results_dir=ROOT / "results") -> list[dict]:
    """Every stored session once (a key written by two overlapping shard runs is kept once, the last stored row, as in
    paper/snapshot.py); warns when sessions were produced by different code (prompts, method code or model configs
    changed between runs)."""
    rows = {}
    for f in sorted((results_dir / experiment / model).glob("shard*of*.jsonl")):
        if f.name.endswith(".manifests.jsonl"):
            continue
        for line in f.open():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # a line still being written
                continue
            rows[r["key"]] = r
    hashes = {r.get("code_hash") for r in rows.values()}
    if len(hashes) > 1:
        warnings.warn(f"{experiment}/{model}: sessions from {len(hashes)} code versions {sorted(map(str, hashes))}",
                      stacklevel=2)
    return list(rows.values())


def ck_options() -> dict[str, str]:
    return json.loads(CK_OPTIONS.read_text()) if CK_OPTIONS.exists() else {}

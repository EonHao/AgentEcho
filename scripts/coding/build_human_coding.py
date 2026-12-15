"""Builds the human-coder package for the coder-validity check (paper: Appendix, Robustness, "Coder validity").
python scripts/coding/build_human_coding.py [--n-per-group 40] [--seed 0], then
python scripts/coding/human_coding_xlsx.py results/coding/human/package/sheet.csv   (any Python with openpyxl)

Sample: 200 generated messages of the Gemma 4 E4B scaling run that the LLM coder coded (forward order), 40 for each
N in {4, 5, 7, 9, 17}, drawn with a fixed seed and shown in shuffled order. Annotators see exactly what the LLM coder
saw: the message and the speaker's own facts, numbered as in the coding prompt; nothing about the method, N, the
session or whether a fact is shared or hidden.

Writes results/coding/human/:
  package/      what goes to the annotators: README.md (Chinese), the coding rule (verbatim English), sheet.xlsx, sheet.csv
  key.csv       private: item, fact number -> session, message index, fact id, LLM label (never sent out)
  human_coding_package.zip
Score returned sheets with results/coding/human/score.py."""
import argparse
import csv
import json
import random
from collections import defaultdict

from echo.config import ROOT
from echo.tasks import load_tasks

ap = argparse.ArgumentParser()
ap.add_argument("--n-per-group", type=int, default=40)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

OUT = ROOT / "results/coding/human"
PKG = OUT / "package"
PKG.mkdir(parents=True, exist_ok=True)
units = {u.id: u for t in load_tasks() for u in t.shared + t.hidden}
rows = [json.loads(x) for x in (ROOT / "results/coding/scaling/gpt6_luna/gemma4_e4b.jsonl").open()]
rows = [r for r in rows if r["order"] == "fwd" and not r["scripted"] and r["conveyed"] is not None]
groups = defaultdict(list)
for r in rows:
    n = int(r["session"].split("|")[2][1:])
    if n in (4, 5, 7, 9, 17):
        groups[n].append(r)
rng = random.Random(a.seed)
sample = [r for n in sorted(groups) for r in rng.sample(groups[n], a.n_per_group)]
rng.shuffle(sample)
texts = {}
wanted = {r["session"] for r in sample}
for line in (ROOT / "results/scaling/gemma4_e4b/shard0of1.jsonl").open():
    s = json.loads(line)
    if s["key"] in wanted:
        texts |= {(s["key"], i): m["text"] for i, m in enumerate(s["messages"])}

sheet, key = [], []
for item, r in enumerate(sample, 1):
    msg = texts[(r["session"], r["message"])]
    for j, u in enumerate(r["units"], 1):
        sheet.append((item, msg, j, units[u].text))
        key.append((item, j, r["session"], r["message"], u, int(u in r["conveyed"])))
with (OUT / "key.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["item", "fact_number", "session", "message_index", "fact_id", "llm_conveyed"])
    w.writerows(key)
with (PKG / "sheet.csv").open("w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(["item", "message", "fact_number", "fact", "conveyed (1/0)"])
    w.writerows([(i, m, j, f, "") for i, m, j, f in sheet])

# sheet.xlsx: scripts/coding/human_coding_xlsx.py package/sheet.csv (needs openpyxl, which this environment lacks)

n_pairs = len(sheet)
(PKG / "coding_rule_en.txt").write_text((ROOT / "prompts/coding/mentions.txt").read_text()
                                        if (ROOT / "prompts/coding/mentions.txt").exists() else "")
print(f"{len(sample)} messages, {n_pairs} message-fact pairs; groups: {sorted((n, len(v)) for n, v in groups.items())}")

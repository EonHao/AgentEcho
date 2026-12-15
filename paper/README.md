# Tables and figures

Everything here runs without a model: `make paper` (or `python make_tables.py && python make_figures.py` in this
directory) writes every data table of the paper as a LaTeX tabular and the results figures as PDF to `out/`, and
prints the numbers the text quotes.

## Data

| File | What | Built by |
|---|---|---|
| `data/sessions.jsonl.gz` | one line per session of every run in the paper: task, session, method and its parameters, N, k, T, e, accuracy, common-knowledge share, majority, tokens, bytes, truncation, code and config hashes; no transcripts | `snapshot.py --paper` over `results/` |
| `data/coding.json` | numbers that rest on content coding: echo share (Figure 3a), information sampling (Table 8), coder reliability, reach and sampling in orchestrator-worker summaries (Appendices A.8, A.9) | `snapshot_coding.py` over `results/` and `results/coding/` |
| `data/members.json` | accuracy of the original members in the scaling run, before and after the discussion (Table 6) | `snapshot_members.py` over `results/` |
| `data/recorded.json` | Tables 9 and 11, whose per-session results are not part of the release (below) | recorded from the runs |

A session stored twice counts once (its last stored row). Accuracy and common-knowledge share are averaged over the
sessions of a task, then over tasks; tokens and bytes are averaged over sessions. In the orchestrator-worker tables,
accuracy is pooled over N, k, tasks and sessions, and Blind and back-channel sessions are paired by (task, N, k,
session) for the McNemar test.

## Map

| Paper | Output | Source |
|---|---|---|
| Table 1, main results | `out/table1_main.tex` | `main` |
| Table 2, ablations | `out/table2_ablations.tex` | `main`, `ablations`, `rounds` |
| Figure 3, scaling | `out/fig3_scaling.pdf` | `scaling`, `scaling_consilience`, `references`, coding |
| Table 3, orchestrator-worker | `out/table3_orchestrator_worker.tex` | `orchestrator_worker`, `orchestrator_worker_kv`, `references` |
| Table 4, BC-HP | `out/table4_bchp.tex` | `bcp_main` |
| Table 5, holdings or history | `out/table5_reveal_unique.tex` | `main`, `reveal_unique` |
| Table 6, original members | `out/table6_original_members.tex` | `data/members.json` (`scaling`) |
| Figure 4, confederates | `out/fig4_confederates.pdf` | `confederates` |
| Table 7, relay dose-response | `out/table7_relay.tex` | `relay_dose`, `relay_dose_kv` |
| Table 8, information sampling | `out/table8_sampling.tex` | coding of `scaling` (Gemma 4 E4B, Default) |
| Table 9, reworded holdings (relay) | `out/table9_reworded_relay.tex` | `data/recorded.json` |
| Table 10, KVComm by ratio and N | `out/table10_kvcomm.tex` | `orchestrator_worker_kv` |
| Table 11, greedy decoding | `out/table11_greedy.tex` | `data/recorded.json` |

Figures 1, 2 and 5 are diagrams, not data.

## Recorded values

Tables 9 and 11 are stored as their final numbers in `data/recorded.json`. Table 9 comes from an earlier two-agent
relay script; Table 11 is `orchestrator_worker{,_kv}.yaml` with `sampling: {temperature: 0}` and thinking off.

## Rebuilding the snapshot from your own runs

```bash
python paper/snapshot.py --paper | gzip > paper/data/sessions.jsonl.gz   # from the repository root
python paper/snapshot_coding.py
python paper/snapshot_members.py
```

`snapshot.py` uses the standard library only, so it can run on the machine that holds `results/`
(`--max-mbps` caps its read rate on shared storage) and the output can be merged with `cat`.

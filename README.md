# More Agents, More Echo

Code and data for **More Agents, More Echo: Why LLM Multi-Agent Systems Overlook What Only One Agent Knows**.

Enhao Huang\*, Nanjun Zhou\*, Yiming Li†, Mengze Hong, Benying Tan, Zhan Qin, Kui Ren
(\* equal contribution, † corresponding author)

When the facts that favor the right answer are spread across agents while the facts they share point elsewhere, an
LLM multi-agent system follows the shared facts, and adding agents makes it worse: agents keep repeating what everyone
already holds (echo). The **back-channel** fixes this. Agents broadcast 8-byte fingerprints of what they hold, and each
speaker relays only what some recipient lacks. It needs no training and works with discussions, orchestrator-worker
systems and latent communication (KV relay, KVComm, LatentMAS).

## Setup

Python 3.12, with [uv](https://docs.astral.sh/uv/):

```bash
make install            # or: uv pip install -e ".[dev]"  (add latent, paper as needed)
cp .env.example .env    # API keys and model server URLs
make test               # 131 tests, mock model only, about a minute
```

## Reproduce the tables and figures

`paper/data/` holds per-session results of every run in the paper, so no model is needed:

```bash
make paper              # -> paper/out/table*.tex, fig*.pdf
```

`paper/README.md` maps every table and figure to its config and data.

## Run the experiments

| Model | How it runs | Config |
|---|---|---|
| Ministral 3 3B Instruct | vLLM server (`scripts/serve_vllm.sh`); in process for latent protocols | `ministral3_3b` |
| Gemma 4 E4B | vLLM server; in process for latent protocols | `gemma4_e4b` |
| GPT-6 Luna | OpenAI-compatible API | `gpt6_luna` |
| Qwen3.6-Plus | OpenAI-compatible API | `qwen36_plus` |

```bash
python scripts/run.py configs/experiments/smoke.yaml --model gpt6_luna          # one task, two rounds

python scripts/calibrate.py --model gpt6_luna --method agentprune               # AgentPrune and BANDMAS are fitted
python scripts/calibrate.py --model gpt6_luna --method bandmas                  # on held-out tasks first

for i in 0 1 2 3; do                                                            # Table 1 in four processes
  python scripts/run.py configs/experiments/main.yaml configs/experiments/references.yaml \
    --model gpt6_luna --shard $i/4 &
done

python scripts/run.py configs/experiments/orchestrator_worker_kv.yaml --model gemma4_e4b --hf   # latent protocols
```

Results go to `results/<experiment>/<model>/` (one JSON line per session, with the transcript) and model calls are
cached in `cache/`, so an interrupted run resumes where it stopped.

| Paper | Configs |
|---|---|
| Table 1 | `main`, `references` |
| Table 2 | `ablations`, `rounds` |
| Figure 3, Table 6 | `scaling`, `scaling_consilience`, `references` |
| Table 3, Table 10 | `orchestrator_worker`, `orchestrator_worker_kv` |
| Table 4 | `bcp_references`, then `bcp_main` |
| Table 5 | `reveal_unique` |
| Figure 4 | `confederates` |
| Table 7 | `relay_dose`, `relay_dose_kv` |
| Reworded holdings | `reworded`, `bcp_reworded` |

Content coding (Figure 3a, Table 8, Appendices A.8 and A.9) labels every message with GPT-6 Luna:

```bash
python scripts/coding/code_messages.py scaling --model gemma4_e4b
python scripts/coding/extract_ow_summaries.py
python scripts/coding/code_messages.py ow_summary_coding --model gemma4_e4b
python paper/snapshot_coding.py
```

## Data

- **HiddenBench** (Li, Naito and Shirado, 2026; MIT) is included unchanged in `data/raw/hiddenbench/`.
  `data/derived/` holds the common-knowledge options and rewordings built by `scripts/data/`.
- **BC-HP** is built from BrowseComp-Plus (Chen et al., 2026), which is distributed encrypted, so we ship the builder
  rather than the data: decrypt BrowseComp-Plus as its authors describe, set `BCP_PARQUET_DIR`, and run
  `scripts/data/build_bcp.py`, then `bcp_references` and `scripts/data/select_bcp.py`.

## Code

```
src/echo/
  tasks/      tasks and holdings: HiddenBench, BC-HP, N scaling, rewording
  llm/        OpenAI-compatible client, SQLite call cache, mock model
  harness/    discussion, orchestrator-worker, single agent, Consilience, voting
  methods/    the back-channel and the baselines, as hooks on one loop
  latent/     KV relay (full, int4), KVComm, LatentMAS
  runner/     configs -> sessions, sharded resumable runs, calibration
  coding/     LLM content coder
  analysis/   metrics and the information sampling model
configs/      one file per model, one per experiment
prompts/      all prompts (HiddenBench's verbatim)
scripts/      run, calibrate, serve_vllm.sh, data/, coding/
paper/        per-session results and the table and figure scripts
tests/
```

The discussion and orchestrator-worker loops are written once; every method, ours included, plugs in through a few
hooks (`src/echo/methods/base.py`). The back-channel is `src/echo/methods/backchannel.py`: fingerprints are
the first 8 bytes of the SHA-256 of a fact, and when holdings are worded differently the list form
(`backchannel_list`) sends a short list of holdings instead.

## Citation

```bibtex
@article{huang2026echo,
  title   = {More Agents, More Echo: Why {LLM} Multi-Agent Systems Overlook What Only One Agent Knows},
  author  = {Huang, Enhao and Zhou, Nanjun and Li, Yiming and Hong, Mengze and Tan, Benying and Qin, Zhan and Ren, Kui},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

MIT. HiddenBench (`data/raw/hiddenbench/`, `prompts/hiddenbench/`) is MIT-licensed by its authors.

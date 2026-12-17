<div align="center">

<h1>More Agents, More Echo</h1>

<h3>Why LLM Multi-Agent Systems Overlook What Only One Agent Knows</h3>

<p>
Enhao Huang<sup>1*</sup>&nbsp;&nbsp;
Nanjun Zhou<sup>1*</sup>&nbsp;&nbsp;
Yiming Li<sup>2†</sup>&nbsp;&nbsp;
Mengze Hong<sup>3</sup>&nbsp;&nbsp;
Benying Tan<sup>4</sup>&nbsp;&nbsp;
Zhan Qin<sup>1</sup>&nbsp;&nbsp;
Kui Ren<sup>1</sup>
</p>

<p>
<sup>1</sup>The State Key Laboratory of Blockchain and Data Security, Zhejiang University<br>
<sup>2</sup>Nanyang Technological University&nbsp;&nbsp;
<sup>3</sup>The Hong Kong Polytechnic University<br>
<sup>4</sup>School of Artificial Intelligence, Guilin University of Electronic Technology<br>
<sub><sup>*</sup>Equal contribution&nbsp;&nbsp;&nbsp;<sup>†</sup>Corresponding author</sub>
</p>

<p>
<a href="https://arxiv.org/abs/2612.24280"><img src="https://img.shields.io/badge/arXiv-2612.24280-b31b1b?style=flat-square" alt="arXiv:2612.24280"></a>
<a href="https://huggingface.co/papers/2612.24280"><img src="https://img.shields.io/badge/HF%20Papers-2612.24280-ffd21e?style=flat-square" alt="Hugging Face Paper"></a>
<img src="https://img.shields.io/badge/Python-3.12-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.12">
<img src="https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square" alt="MIT License">
</p>

<img src="assets/teaser.png" width="72%" alt="Left: agents say what they hold, so a shared fact gets N voices and the group votes for the wrong option. Right: with the back-channel, agents say only what the others lack, and the group votes for the right option.">

</div>

> **TL;DR** &nbsp; When the facts that favor the right answer are spread across agents, LLM multi-agent systems follow
> the facts they all share instead, and adding agents makes it worse. The cause is *echo*: agents spend their messages
> on what the others already know. A **back-channel** that lets each agent see who holds what fixes it, with no
> training and fewer tokens.

## The problem

A multi-agent system is useful when the knowledge a task needs is spread across agents: each holds different documents,
tools or data, and the system must bring them together to decide. Social psychology has studied this setting in human
groups for forty years under the name *hidden profile*. Every member holds the same shared facts, which point to a
plausible but wrong option, and each member also holds a few unique facts that together reveal the right one. Groups
rarely find it, because discussion keeps returning to what everyone already knows.

LLM agents fall into the same trap, and adding agents does not help. On HiddenBench, four Gemma agents answer correctly
30% of the time. With 17 agents, accuracy drops to 10%, below a single agent reasoning over its own facts.

## Why: echo

Agents say what they hold. Every agent holds every shared fact, so each added agent repeats each shared fact once more,
while each unique fact is still said only once. With four agents, 87% of what an agent conveys is already known to its
recipient. With 17 agents, the share is 98%. The decision ends up counting claims rather than weighing them by origin,
which is the failure that truth discovery warns about when sources copy one another.

The effect is causal. Scripted *confederates* that repeat the shared facts lower accuracy, while confederates that
repeat a hidden fact raise it by up to 27 points, even though neither adds new information.

<p align="center">
<img src="assets/confederates.png" width="52%" alt="Change in accuracy and common-knowledge vote share as scripted confederates are added: repeating shared facts lowers accuracy, repeating new facts raises it.">
</p>

Existing remedies, such as asking agents to share everything, prompting them to model others' minds, or adding a
coordinator, all decide what to say from the sender's side. None of them lets the sender see who already knows what.

## The fix: a back-channel

<p align="center">
<img src="assets/method.png" width="100%" alt="The back-channel in three steps: every agent broadcasts 8-byte fingerprints of its facts; each speaker finds the facts some recipient lacks; each missing fact is relayed once.">
</p>

1. **Broadcast fingerprints.** Every agent sends the first 8 bytes of the SHA-256 hash of each fact it holds, about 150
   bytes per discussion in total.
2. **Find what someone lacks.** Before speaking, an agent compares its facts with the fingerprints of its recipients.
3. **Relay each missing fact once.** It says only what some recipient lacks and skips what an earlier speaker has
   already relayed.

No shared fact is repeated, and each hidden fact reaches the decision exactly once. The back-channel needs no training,
and the same rule applies to discussions, orchestrator–worker systems and latent communication, where the agents relay
key–value caches instead of text (full or int4 KV relay, KVComm, LatentMAS). When the agents word their facts
differently, they exchange a short list of their holdings instead of fingerprints.

## Results

On the 65 HiddenBench tasks, the back-channel is the most accurate method for all four models, and it is also among the
cheapest.

| Model | Default | Strongest baseline | **Back-channel** |
|:--|:--:|:--:|:--:|
| Ministral 3 3B | 33.5 % · 38.0k | 65.9 % · 36.3k (Reveal-All) | **73.9 % · 28.5k** |
| Gemma 4 E4B | 30.0 % · 26.7k | 78.5 % · 30.9k (Reveal-All) | **93.8 % · 22.7k** |
| GPT-6 Luna | 34.7 % · 34.6k | 96.0 % · 35.6k (Reveal-All) | **96.8 % · 28.6k** |
| Qwen3.6-Plus | 20.7 % · 72.6k | 94.1 % · 471.3k (Consilience) | **96.6 % · 51.9k** |

<sub>Accuracy (share of votes for the correct option) · tokens per decision. Ten baselines in total: Default (HiddenBench), AgentPrune,
BANDMAS, Share All, Informing Asymmetry, theory-of-mind prompting, Reveal-All, Share-on-request, Secretary and
Consilience.</sub>

The gap widens as agents are added. With the back-channel, Gemma stays above 91% accuracy from 4 to 17 agents, while
every other method declines, and it remains the cheapest method at every size.

<p align="center">
<img src="assets/scaling.png" width="52%" alt="Echo share, accuracy, common-knowledge vote share and tokens per decision as the number of Gemma agents grows from 4 to 17.">
</p>

The trap and the fix carry over to orchestrator–worker systems, to latent communication, and to BC-HP, a hidden-profile
version of BrowseComp-Plus built from real web documents.

## Getting started

Python 3.12 with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/EonHao/AgentEcho.git && cd AgentEcho
make install            # or: uv pip install -e ".[dev,latent,paper]"
cp .env.example .env    # API keys and model server URLs
make test               # 131 tests on a mock model, about a minute
```

### Reproduce every table and figure

`paper/data/` holds the per-session results of every run in the paper, so no model is needed:

```bash
make paper              # -> paper/out/table*.tex, fig*.pdf
```

`paper/README.md` maps each table and figure to its config and data.

### Run the experiments

| Model | How it runs | Config |
|:--|:--|:--|
| Ministral 3 3B Instruct | vLLM server (`scripts/serve_vllm.sh`); in process for latent protocols | `ministral3_3b` |
| Gemma 4 E4B | vLLM server; in process for latent protocols | `gemma4_e4b` |
| GPT-6 Luna | OpenAI-compatible API | `gpt6_luna` |
| Qwen3.6-Plus | OpenAI-compatible API | `qwen36_plus` |

```bash
# smoke test: one task, two rounds
python scripts/run.py configs/experiments/smoke.yaml --model gpt6_luna

# AgentPrune and BANDMAS are first fitted on held-out tasks
python scripts/calibrate.py --model gpt6_luna --method agentprune
python scripts/calibrate.py --model gpt6_luna --method bandmas

# Table 1, split over four processes
for i in 0 1 2 3; do
  python scripts/run.py configs/experiments/main.yaml configs/experiments/references.yaml \
    --model gpt6_luna --shard $i/4 &
done

# latent protocols load the model in process
python scripts/run.py configs/experiments/orchestrator_worker_kv.yaml --model gemma4_e4b --hf
```

Results go to `results/<experiment>/<model>/` as one JSON line per session, with the transcript. Model calls are cached
in `cache/`, so an interrupted run resumes where it stopped.

<details>
<summary><b>Which config produces which result</b></summary>

| Paper | Configs |
|:--|:--|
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

</details>

### Data

- **HiddenBench** (Li, Naito and Shirado, 2026; MIT) is included unchanged in `data/raw/hiddenbench/`. `data/derived/`
  holds the common-knowledge options and rewordings built by `scripts/data/`.
- **BC-HP** is built from BrowseComp-Plus (Chen et al., 2026) and released on the Hugging Face Hub as
  [`yuzhe/bc-hp`](https://huggingface.co/datasets/yuzhe/bc-hp): all 442 tasks, plus the 65 hidden-profile tasks used for
  Gemma 4 E4B and Ministral 3 3B. Text fields are encrypted as in BrowseComp-Plus; the dataset card shows how to decrypt
  them. To rebuild it, decrypt BrowseComp-Plus as its authors describe, set `BCP_PARQUET_DIR`, and run
  `scripts/data/build_bcp.py`, then `bcp_references` and `scripts/data/select_bcp.py`.

## Code layout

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

The discussion and orchestrator–worker loops are written once, and every method, ours included, plugs in through a few
hooks (`src/echo/methods/base.py`). The back-channel is
[`src/echo/methods/backchannel.py`](src/echo/methods/backchannel.py). For reworded holdings, the list form
(`backchannel_list`) sends a short list of holdings instead of fingerprints.

## Citation

```bibtex
@article{huang2026echo,
  title   = {More Agents, More Echo: Why {LLM} Multi-Agent Systems Overlook What Only One Agent Knows},
  author  = {Huang, Enhao and Zhou, Nanjun and Li, Yiming and Hong, Mengze and
             Tan, Benying and Qin, Zhan and Ren, Kui},
  journal       = {arXiv preprint arXiv:2612.24280},
  year          = {2026},
  eprint        = {2612.24280},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.24280}
}
```

## License

MIT. HiddenBench (`data/raw/hiddenbench/`, `prompts/hiddenbench/`) is MIT-licensed by its authors.

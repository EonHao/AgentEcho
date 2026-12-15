"""python scripts/run.py configs/experiments/main.yaml --model gpt6_luna [--shard 0/4] [--limit N] [--workers K] [--hf]
                         [--methods default share_all ...] [--keys FILE]
--hf loads the model in process (echo.latent), required for KV protocols; otherwise the model's endpoint is used.
Several experiments run one after another with the same model (loaded once). With --hf, "[hf] <model> loaded" is printed
as soon as the model is in memory, for launchers that wait for a ready line.
--keys FILE (one session key per line) runs only those sessions, replacing the hash partition of --shard, which then
only names the result file (shard k of n). It rebalances a run across processes: split the unfinished keys of the
run into one list per process. The restriction is applied here, in the CLI, so the package source and with it the
code hash stamped on the sessions stay unchanged."""
import argparse
from pathlib import Path


def restrict_to_keys(keys: set[str], shard_index: int) -> None:
    """Makes echo.runner.run_experiment run only the sessions in `keys`, writing them to shard `shard_index`."""
    import echo.runner.run as runner
    expand_all = runner.expand
    runner.expand = lambda exp, tasks: [j for j in expand_all(exp, tasks) if j.key in keys]
    runner.shard_of = lambda key, n_shards: shard_index


if __name__ == "__main__":
    from echo.runner import run_experiment
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="+")
    ap.add_argument("--model", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--methods", nargs="+", help="run only these methods of the experiment")
    ap.add_argument("--keys", help="run only the sessions whose keys this file lists (one per line)")
    a = ap.parse_args()
    s, n = map(int, a.shard.split("/"))
    if a.keys:
        keys = set(Path(a.keys).read_text().split())
        restrict_to_keys(keys, s)
        print(f"[keys] {len(keys)} sessions listed in {a.keys}; results go to shard {s} of {n}", flush=True)
    model = None
    if a.hf:
        from echo.latent import load_hf_model
        model = load_hf_model(a.model)
        print(f"[hf] {a.model} loaded", flush=True)
    for e in a.experiments:
        print(run_experiment(e, a.model, (s, n), limit=a.limit, workers=a.workers, model=model, methods=a.methods),
              flush=True)

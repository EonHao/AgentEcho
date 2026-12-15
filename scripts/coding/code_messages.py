"""python scripts/coding/code_messages.py main --model gpt6_luna [--coder gpt6_luna] [--methods default reveal_all ...]
[--reliability 0.1]: the share of generated messages coded a second time with the facts in reverse order."""
import argparse

from echo.coding import code_experiment, reliability
from echo.llm import load_model

ap = argparse.ArgumentParser()
ap.add_argument("experiment")
ap.add_argument("--model", required=True)
ap.add_argument("--coder", default="gpt6_luna")
ap.add_argument("--methods", nargs="*")
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--reliability", type=float, default=0.1)
a = ap.parse_args()
n = code_experiment(a.experiment, a.model, load_model(a.coder, concurrency=a.workers), methods=a.methods,
                    workers=a.workers, reliability=a.reliability)
print(f"coded {n} messages; reliability (pairs, agreement, kappa):", reliability(a.experiment, a.model, a.coder))

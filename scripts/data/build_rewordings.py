"""python scripts/data/build_rewordings.py [--model gpt6_luna] [--dataset hiddenbench|bcp]: three rewordings of every
shared unit (data/derived/rewordings.json for HiddenBench facts, data/derived/bcp_rewordings.json for BC-HP excerpts)."""
import argparse
from echo.llm import load_model
from echo.tasks import load_dataset
from echo.tasks.rewording import build_rewordings

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="gpt6_luna")
ap.add_argument("--dataset", default="hiddenbench")
ap.add_argument("--workers", type=int, default=16)
a = ap.parse_args()
prompt = "bcp/reword.txt" if a.dataset == "bcp" else "baselines/reword.txt"
done = build_rewordings(load_model(a.model, concurrency=a.workers), load_dataset(a.dataset), workers=a.workers,
                        dataset=a.dataset, prompt_name=prompt)
left = sum(u.id not in done for t in load_dataset(a.dataset) for u in t.shared)
print(len(done), "units reworded;", left, "without three wordings (rerun, or rerun with another --model)")

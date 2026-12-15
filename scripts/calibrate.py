"""python scripts/calibrate.py --model gpt6_luna --method agentprune [--n 4 3] [--folds 0 1 2 3 4] [--workers 8]
   python scripts/calibrate.py --model gpt6_luna --method bandmas [--workers 8]"""
import argparse

from echo.config import ROOT, load_yaml
from echo.llm import load_model
from echo.runner import profile_bandmas, train_agentprune
from echo.tasks import FOLDS, load_tasks

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--method", choices=["agentprune", "bandmas"], required=True)
ap.add_argument("--n", type=int, nargs="+", default=[4, 3])
ap.add_argument("--folds", type=int, nargs="+", default=list(range(FOLDS)))
ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()
cfg, model, tasks = load_yaml(ROOT / "configs" / "calibration.yaml"), load_model(a.model), load_tasks()
if a.method == "agentprune":
    for n in a.n:
        for fold in a.folds:
            art = train_agentprune(model, tasks, n, fold, rounds=cfg["rounds"], workers=a.workers, **cfg["agentprune"])
            print(f"n={n} fold={fold}: kept {len(art['kept_edges'])} edges")
else:
    from echo.methods.bandmas import label_diagnostics
    print("profiled", profile_bandmas(model, tasks, rounds=cfg["rounds"], workers=a.workers, **cfg["bandmas"]), "tasks")
    print("labels:", label_diagnostics(a.model, cfg["rounds"]))

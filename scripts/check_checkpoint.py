#!/usr/bin/env python3
"""Run plan §2.2: integrity check of a GNN run before it is resumed.

- last.pt loads and holds model, optimizer, scheduler, early-stopping, best-checkpoint, RNG and history;
- best.pt re-scored on the validation split reproduces the validation AP stored in best.json.
Writes runs/checks/<version>_checkpoint.json and the per-graph validation scores (.npz).
Never writes into the run directory (so a later tune-threshold/test is not skipped by mistake).

Run from the main repository root (relative ./data paths), with sys.path pointing at the code tree:
    python scripts/check_checkpoint.py --hyperparams <config.json> [--code /home/sempai/Projects/vm-frozen]
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--hyperparams", required=True)
ap.add_argument("--code", default="/home/sempai/Projects/vm-frozen")
ap.add_argument("--out", default="runs/checks")
ap.add_argument("--tolerance", type=float, default=0.0005)
args = ap.parse_args()
sys.path.insert(0, args.code)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from models.gnn.gat.hyperparams import GatHyperParams  # noqa: E402
from models.gnn.gat.test_gat import TestGAT  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("check_checkpoint")
hp = GatHyperParams(Path(args.hyperparams))
run_dir = Path(hp.training.checkpoint_dir) / hp.meta.version
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
report = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "hyperparams": args.hyperparams, "code": args.code,
          "run_dir": str(run_dir)}

state = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
need = ["epoch", "finished", "model", "optimizer", "scheduler", "best_checkpoint", "early_stopping", "rng", "history"]
report["last_pt"] = {
    "keys_missing": [k for k in need if k not in state],
    "epoch_index": state["epoch"], "epochs_done": state["epoch"] + 1, "finished": state["finished"],
    "best_checkpoint": {k: float(v) if isinstance(v, float) else v for k, v in state["best_checkpoint"].items()},
    "early_stopping": state["early_stopping"],
    "rng_keys": sorted(state["rng"].keys()),
    "history_len": len(state["history"]),
    "optimizer_lr": [g["lr"] for g in state["optimizer"]["param_groups"]],
}
best = json.loads((run_dir / "best.json").read_text())
report["best_json"] = {"epoch": best["epoch"], "value": best["value"]}

hp.testing.model_path = str(run_dir / "best.pt")
tester = TestGAT(hp, log, directory=hp.dataset.valid, check_leakage=False)
labels, probs = tester.scores(tester.loader)
anomaly = int(tester.label_encoder.transform(["anomaly"])[0])
y, s = (labels == anomaly).astype(int), probs[:, anomaly]
ap_v, auc_v = float(average_precision_score(y, s)), float(roc_auc_score(y, s))
np.savez_compressed(out / f"{hp.meta.version}_best_valid_scores.npz", labels=y, scores=s,
                    graph=np.array([Path(str(k[0])).stem for k in tester.loader.dataset.keys]))
report["rescored_best"] = {"graphs": int(len(y)), "anomalies": int(y.sum()), "val_ap": ap_v, "val_roc_auc": auc_v,
                           "stored_val_ap": best["value"], "abs_diff": abs(ap_v - best["value"])}
report["passed"] = (not report["last_pt"]["keys_missing"]) and abs(ap_v - best["value"]) <= args.tolerance
(out / f"{hp.meta.version}_checkpoint.json").write_text(json.dumps(report, indent=2, default=str))
log.info("checkpoint check %s: val AP %.4f (stored %.4f), last.pt epochs %d, missing keys %s",
         "PASSED" if report["passed"] else "FAILED", ap_v, best["value"], state["epoch"] + 1,
         report["last_pt"]["keys_missing"])
sys.exit(0 if report["passed"] else 1)

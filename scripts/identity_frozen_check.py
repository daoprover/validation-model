#!/usr/bin/env python3
"""C38 identity check, second stage: separate GPU non-determinism from a code change.

The first check (ident_gine_v_12_0_w2_20261206) re-scored GINE v_12_0 on validation with the dev code
(tag paper-run-2026-12-w2) and found max |Δscore| 1.3e-6 vs the stored scores (4 of 44,482 graphs above
1e-6; ΔAP 6e-8), so it failed its 1e-6 tolerance. Here the SAME produce function runs with the FROZEN code
(tag paper-baseline-2026-12) first on sys.path, so we get a frozen re-score and three comparisons:
    frozen vs stored   (how far does a re-score of unchanged code move?)
    dev    vs frozen   (what does the code change add?)
    dev    vs stored   (already measured)
Pass rule, fixed before the frozen re-score is seen (2026-12-06 08:20):
    dev-vs-frozen max|Δ| <= max(1e-5, 2 * frozen-vs-stored max|Δ|)  and  |ΔAP(dev, stored)| <= 1e-6.
On pass: runs/checks/identity_w2.ok is written. Decision record: runs/checks/identity_w2_decision.json.
Queue job only (reads the graph cache on the HDD and uses the GPU).
"""
import importlib.util
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

FROZEN = "/home/sempai/Projects/vm-frozen"
DEV = "/home/sempai/Projects/vm-run-w2"
PY = sys.executable
RESCORE = Path("/mnt/mydrive/validation-model/paper_run/rescore")
STORED = "data/models/v8/gine/v_12_0/scores_valid.npz"
DEV_FRESH = RESCORE / "identity_w2_gine_v_12_0_valid.npz"
FROZEN_FRESH = RESCORE / "identity_frozen_gine_v_12_0_valid.npz"
CHECKS = Path("runs/checks")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("identity_frozen_check")

if not FROZEN_FRESH.exists():
    spec = importlib.util.spec_from_file_location("rescore_identity", f"{DEV}/evaluation/rescore_identity.py")
    ri = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ri)          # may put the dev tree on sys.path; models.* are imported lazily
    assert not any(m == "models" or m.startswith("models.") for m in sys.modules), "models imported too early"
    sys.path.insert(0, FROZEN)           # frozen code wins for every lazy import inside produce
    ri.produce(f"{FROZEN}/models/gnn/gine/hyperparams_v8_nc.json", "gnn", "valid", str(FROZEN_FRESH), log)
    import models.gnn.gat.test_gat as tg
    assert tg.__file__.startswith(FROZEN), tg.__file__


def compare(fresh, stored, name):
    out = CHECKS / f"identity_{name}.json"
    subprocess.run([PY, f"{DEV}/evaluation/rescore_identity.py", "compare", "--fresh", str(fresh), "--stored", str(stored),
                    "--atol", "1e-6", "--out", str(out)], check=False)
    return json.loads(out.read_text())


fs = compare(FROZEN_FRESH, STORED, "frozen_vs_stored")
df = compare(DEV_FRESH, FROZEN_FRESH, "dev_vs_frozen")
ds = compare(DEV_FRESH, STORED, "dev_vs_stored")
limit = max(1e-5, 2 * fs["max_abs_diff"])
d_ap = abs(ds["ap"]["fresh"] - ds["ap"]["stored"])
passed = df["max_abs_diff"] <= limit and d_ap <= 1e-6 and not fs["problems"] and not df["problems"]
decision = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rule": "dev-vs-frozen max|d| <= max(1e-5, 2*frozen-vs-stored max|d|) and |dAP(dev,stored)| <= 1e-6",
            "frozen_vs_stored_max_abs_diff": fs["max_abs_diff"], "frozen_vs_stored_graphs_beyond_1e-6": fs["graphs_beyond_atol"],
            "dev_vs_frozen_max_abs_diff": df["max_abs_diff"], "dev_vs_frozen_graphs_beyond_1e-6": df["graphs_beyond_atol"],
            "dev_vs_stored_max_abs_diff": ds["max_abs_diff"], "dev_vs_stored_abs_dAP": d_ap, "limit": limit, "passed": passed}
(CHECKS / "identity_w2_decision.json").write_text(json.dumps(decision, indent=2))
log.info("identity decision: %s", decision)
if passed:
    (CHECKS / "identity_w2.ok").write_text(json.dumps(decision) + "\n")
sys.exit(0 if passed else 1)

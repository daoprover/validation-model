"""Build reports/w3_subsample.json from data/models/paper/w3_subsample/<dir>/summary.json (run from the main repo)."""
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

DIRS = {"v1": "v1", "v3": "v3_r2", "v4a_exact": "v4a_exact", "v5": "v5"}
RUN_IDS = {"v1": "tab_subsample_v1_s42_20261206", "v3": "tab_subsample_v3_s42_r2_20261206",
           "v4a_exact": "tab_subsample_v4a_exact_s42_20261206", "v5": "tab_subsample_v5_s42_20261206"}
SETS = {"v1": ("models/tabular/hyperparams_v4.json", "data/models/v4/tabular/v_7_0"),
        "v3": ("models/tabular/hyperparams_v5_f3.json", "data/models/v5/tabular/v_8_0"),
        "v4a_exact": ("models/tabular/hyperparams_paper_v4a_exact.json", "data/models/paper/tabular/v_17_0"),
        "v5": ("models/tabular/hyperparams_v7_f5.json", "data/models/v7/tabular/v_11_0")}


def ap_auc(path):
    z = np.load(path)
    y = np.array([label != "white" for label in z["labels"].tolist()], dtype=int)
    return float(average_precision_score(y, z["scores"])), float(roc_auc_score(y, z["scores"]))


def seed_runs(base):
    out = {}
    for seed, suffix in ((42, ""), (43, "_s43"), (44, "_s44")):
        d = Path(base + suffix)
        if (d / "scores_test.npz").exists():
            out[str(seed)] = {"valid_ap": ap_auc(d / "scores_valid.npz")[0], "test_ap": ap_auc(d / "scores_test.npz")[0]}
    return out


report = {"what": "W3.3 Tier-2 substitute (C23): tree models retrained on 5 random draws of 80% of the training "
                  "Louvain groups (graph_meta louvain_id, recomputed per split: 158,317 train groups, largest 100 graphs); "
                  "tree seed fixed at 42; validation (grid choice, threshold) and test unchanged. "
                  "SD = sample SD over the 5 draws (ddof 1).",
          "script": "scripts/group_subsample_trees.py (vm-run-w2@b50dd691cdd7)", "draw_seeds": "1000..1004",
          "job_lists": ["runs/cpu_jobs/w3_subsample_20261206.tsv", "runs/cpu_jobs/w3_subsample_resume_20261206.tsv"],
          "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "sets": {}}
for name, (config, base) in SETS.items():
    summary = json.loads(Path(f"data/models/paper/w3_subsample/{DIRS[name]}/summary.json").read_text())
    entry = summary["models"][Path(config).stem]
    full = seed_runs(base)
    seeds_test = [v["test_ap"] for v in full.values()]
    seeds_valid = [v["valid_ap"] for v in full.values()]
    report["sets"][name] = {
        "run_id": RUN_IDS[name], "output": f"data/models/paper/w3_subsample/{DIRS[name]}", "config": config,
        "reference_run": base, "groups": entry["groups"],
        "test_ap": entry["test_ap"], "valid_ap": entry["valid_ap"], "test_roc_auc": entry["test_roc_auc"],
        "valid_roc_auc": entry["valid_roc_auc"],
        "draws": [{k: d[k] for k in ("draw", "groups_kept", "train_graphs", "train_anomalies")}
                  | {"valid_ap": d["valid"]["ap"], "test_ap": d["test"]["ap"], "test_roc_auc": d["test"]["roc_auc"]}
                  for d in entry["draws"]],
        "full_train_seed42": full.get("42"),
        "tree_seeds_full_train": full,
        "tree_seed_sd": {"test_ap": float(np.std(seeds_test, ddof=1)) if len(seeds_test) > 1 else None,
                         "valid_ap": float(np.std(seeds_valid, ddof=1)) if len(seeds_valid) > 1 else None},
    }
Path("reports/w3_subsample.json").write_text(json.dumps(report, indent=2))
for name, e in report["sets"].items():
    print(f"{name:10s} test AP {e['test_ap']['mean']:.4f} ± {e['test_ap']['sd']:.4f} [{e['test_ap']['min']:.4f}, {e['test_ap']['max']:.4f}] | "
          f"valid AP {e['valid_ap']['mean']:.4f} ± {e['valid_ap']['sd']:.4f} | full s42 test {e['full_train_seed42']['test_ap']:.4f} valid {e['full_train_seed42']['valid_ap']:.4f} | "
          f"tree-seed SD test {e['tree_seed_sd']['test_ap']:.4f} | train graphs {[d['train_graphs'] for d in e['draws']]}")

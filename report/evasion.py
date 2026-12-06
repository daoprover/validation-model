"""Evasion test (plan §8.7): move the counterparty-degree features of test anomalies toward the white medians.

For the tree models on set v4a_exact (v_17_0) and set v5 (v_11_0): each test anomaly's chain columns are
replaced by x + a (median_white - x), a in {0.25, 0.5, 0.75, 1}, with the medians taken over the TRAINING
whites (what an attacker could estimate); whites are unchanged. Two column groups: "degree" (mean / max log
degree, service share, service value share, one-shot share per role; counts and ages left as they are) and
"all_chain" (every cd_/cs_ or ca_ column). Reported: test AP, ROC AUC, recall at the model's validation
threshold, and the drops against the unmodified scores. Stored models and exported matrices only.

usage: python /home/sempai/Projects/vm-dev/report/evasion.py reports/evasion.json
"""

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, "/home/sempai/Projects/vm-run-w2")  # model classes of the trees (TabularModel)

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

FEATURES = Path("/mnt/mydrive/validation-model/paper_run/features")
MODELS = {"tree_v4a_exact (v_17_0)": ("data/models/paper/tabular/v_17_0", "v4a_exact", "ca_"),
          "tree_v5 (v_11_0)": ("data/models/v7/tabular/v_11_0", "v5", ("cd_", "cs_"))}
ALPHAS = (0.25, 0.5, 0.75, 1.0)
DEGREE_SUFFIX = ("_mean_logd", "_max_logd", "_service_frac", "_service_value", "_one_shot_frac")


def load(feature_set, split):
    z = np.load(FEATURES / f"{feature_set}_{split}.npz", allow_pickle=False)
    return z["names"].tolist(), z["raw_labels"].tolist(), z["X"].astype(np.float64), [str(c) for c in z["columns"]]


def metrics(y, s, threshold):
    return {"ap": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s)),
            "recall_at_threshold": float((s[y == 1] >= threshold).mean()),
            "false_alarm_rate": float((s[y == 0] >= threshold).mean())}


def main(out):
    result = {"definition": __doc__.split("\n\n")[1].replace("\n", " "), "alphas": ALPHAS, "models": {}}
    for label, (run, feature_set, prefix) in MODELS.items():
        model = pickle.load(open(f"{run}/model.pkl", "rb"))
        threshold = json.loads(Path(f"{run}/result.json").read_text())["threshold"]
        _, raw_tr, x_tr, cols = load(feature_set, "train")
        names, raw_te, x_te, cols_te = load(feature_set, "test")
        assert cols == cols_te == list(model.columns), "column order differs from the model"
        y_tr = np.array([r != "white" for r in raw_tr], dtype=int)
        y = np.array([r != "white" for r in raw_te], dtype=int)
        median = np.nanmedian(x_tr[y_tr == 0], axis=0)
        chain = [i for i, c in enumerate(cols) if c.startswith(prefix)]
        groups = {"degree": [i for i in chain if cols[i].endswith(DEGREE_SUFFIX)], "all_chain": chain}
        base_scores = model.estimator.predict_proba(x_te)[:, 1]
        stored = np.load(f"{run}/scores_test.npz", allow_pickle=False)
        order = {n: i for i, n in enumerate(stored["names"].tolist())}
        diff = float(np.abs(base_scores - stored["scores"][[order[n] for n in names]]).max())
        base = metrics(y, base_scores, threshold)
        entry = {"run": run, "threshold": threshold, "max_abs_diff_vs_stored_scores": diff, "unmodified": base, "groups": {}}
        for group, idx in groups.items():
            rows = {}
            for a in ALPHAS:
                x = x_te.copy()
                sub = x[np.ix_(y == 1, idx)]
                target = np.broadcast_to(median[idx], sub.shape)
                moved = np.where(np.isnan(sub) | np.isnan(target), sub, sub + a * (target - sub))
                x[np.ix_(y == 1, idx)] = moved
                m = metrics(y, model.estimator.predict_proba(x)[:, 1], threshold)
                m.update({"ap_drop": base["ap"] - m["ap"], "recall_drop": base["recall_at_threshold"] - m["recall_at_threshold"]})
                rows[str(a)] = m
            entry["groups"][group] = {"columns": [cols[i] for i in idx], "by_alpha": rows}
            print(f"{label:24s} {group:9s} " + "  ".join(f"a={a}: AP {rows[str(a)]['ap']:.3f} (-{rows[str(a)]['ap_drop']:.3f}) "
                                                          f"rec {rows[str(a)]['recall_at_threshold']:.3f}" for a in ALPHAS))
        result["models"][label] = entry
        print(f"{label}: unmodified AP {base['ap']:.4f}, recall {base['recall_at_threshold']:.3f}; max |diff| vs stored {diff:.2e}")
    Path(out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "reports/evasion.json")

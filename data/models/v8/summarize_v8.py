"""Summary of the v8 results (per-node chain statistics as GNN input) against v7.

Reads what exists and skips what does not, so it can run after every step of run_v8_gnn.sh:
  * GNNs alone (scores_test.npz): GINE and SAGE+AE with typed nodes (v_8_0), with graph-level chain
    degree (v_10_0) and with per-node chain statistics (v_12_0): AP, ROC AUC, era-neutral AP / AUC,
    and AP on the test graphs that share no counterparty with any training graph;
  * ensembles (result.json + scores_test.npz): e_7_0 against e_8_2, e_8_0, e_8_1, and the as-of
    pair e_6_1 against e_8_3 (GINE trained on node statistics as of each graph's own time).
Output: data/models/v8/summary_v8.json
"""
import json
import logging
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, ".")
from evaluation.ensemble import split_years
from evaluation.families import WHITE
from evaluation.time_match import time_matched_metrics

SHARED = "data/models/v7/test_shared_with_train.npz"
GNNS = {
    "gine typed (v_8_0)": "data/models/v5/gine/v_8_0",
    "gine + graph chain degree (v_10_0)": "data/models/v7/gine/v_10_0",
    "gine + node chain (v_12_0)": "data/models/v8/gine/v_12_0",
    "gine + node chain as-of (v_12_1)": "data/models/v8/gine_asof/v_12_1",
    "sage+ae typed (v_8_0)": "data/models/v5/sage_autoencoder/v_8_0",
    "sage+ae + graph chain degree (v_10_0)": "data/models/v7/sage_autoencoder/v_10_0",
    "sage+ae + node chain (v_12_0)": "data/models/v8/sage_autoencoder/v_12_0",
}
ENSEMBLES = {
    "e_7_0 (best so far)": "data/models/v7/ensemble/e_7_0",
    "e_8_2 = e_7_0 + gine nc": "data/models/v8/ensemble/e_8_2",
    "e_8_0 = e_7_0 + both nc": "data/models/v8/ensemble/e_8_0",
    "e_8_1 = nc replace typed": "data/models/v8/ensemble/e_8_1",
    # No future data: e_6_1 has as-of chain degree in the tabular members, e_8_3 adds the GINE trained
    # on as-of node statistics.
    "e_6_1 (as-of, v7)": "data/models/v7/ensemble/e_6_1",
    "e_8_3 = e_6_1 + gine nc as-of": "data/models/v8/ensemble/e_8_3",
}


def metrics(y, scores, years, none):
    out = {"ap": float(average_precision_score(y, scores)), "auc": float(roc_auc_score(y, scores))}
    matched = time_matched_metrics(y, scores, years)
    out["tm_ap"], out["tm_auc"] = matched["average_precision"], matched["roc_auc"]
    out["ap_no_overlap"] = float(average_precision_score(y[none], scores[none]))
    out["ap_overlap"] = float(average_precision_score(y[~none], scores[~none]))
    return out


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("summary-v8")
    reference = np.load(f"{GNNS['gine + graph chain degree (v_10_0)']}/scores_test.npz")
    names = reference["names"].tolist()
    y = (reference["labels"] != WHITE).astype(int)
    shared = np.load(SHARED)
    by_name = dict(zip(shared["names"].tolist(), shared["shared"].tolist()))
    none = np.array([by_name[n] == 0 for n in names])
    config = json.load(open("models/ensemble/ensemble_v7_f5.json"))
    years = split_years(config, "test", names, logger)
    position = {n: i for i, n in enumerate(names)}

    def aligned(path):
        z = np.load(path)
        order = np.array([position[n] for n in z["names"].tolist()])
        scores = np.empty(len(names))
        scores[order] = z["scores"]
        return scores

    out = {"test": {"graphs": len(y), "anomalies": int(y.sum()), "no_overlap_graphs": int(none.sum()),
                    "no_overlap_anomalies": int(y[none].sum())}, "gnn": {}, "ensemble": {}}
    print(f"{'model':40s} {'AP':>7s} {'AUC':>7s} {'TM AP':>7s} {'TM AUC':>7s} {'AP no-ov':>8s} {'AP ov':>7s}")
    for label, directory in GNNS.items():
        path = f"{directory}/scores_test.npz"
        if not os.path.exists(path):
            continue
        m = out["gnn"][label] = metrics(y, aligned(path), years, none)
        best = f"{directory}/best.json"
        if os.path.exists(best):
            m["best_epoch"] = json.load(open(best)).get("epoch")
        print(f"{label:40s} {m['ap']:7.4f} {m['auc']:7.4f} {m['tm_ap']:7.4f} {m['tm_auc']:7.4f} "
              f"{m['ap_no_overlap']:8.4f} {m['ap_overlap']:7.4f}")
    print()
    print(f"{'ensemble':28s} {'AP':>7s} {'AUC':>7s} {'TM AP':>7s} {'TM AUC':>7s} {'AP no-ov':>8s} {'noDom':>6s} "
          f"{'macro':>6s} {'prec':>6s} {'rec':>6s} {'P@R.9':>6s}")
    for label, directory in ENSEMBLES.items():
        if not os.path.exists(f"{directory}/result.json"):
            continue
        result = json.load(open(f"{directory}/result.json"))
        m = metrics(y, aligned(f"{directory}/scores_test.npz"), years, none)
        test, families = result["stacked"]["test"], result["test_families"]
        m.update(precision=test["at_threshold"]["precision"], recall=test["at_threshold"]["recall"],
                 precision_at_recall_09=test["precision_at_recall_0.9"],
                 ap_without_dominant=families["ap_without_dominant"], macro_ap=families["macro_ap"],
                 false_alarm_rate=families["false_alarm_rate"], valid_cv_ap=result["stacked"]["valid_cv"]["average_precision"],
                 weights=result["weights"])
        out["ensemble"][label] = m
        print(f"{label:28s} {m['ap']:7.4f} {m['auc']:7.4f} {m['tm_ap']:7.4f} {m['tm_auc']:7.4f} "
              f"{m['ap_no_overlap']:8.4f} {m['ap_without_dominant']:6.3f} {m['macro_ap']:6.3f} "
              f"{m['precision']:6.3f} {m['recall']:6.3f} {m['precision_at_recall_09']:6.3f}")
        print("    weights: " + ", ".join(f"{k} {v:+.2f}" for k, v in result["weights"].items()))
    with open("data/models/v8/summary_v8.json", "w") as handle:
        json.dump(out, handle, indent=1)


if __name__ == "__main__":
    main()

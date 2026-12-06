"""Figure data (plan §8.8) for the retrospective result e_8_1 and existing comparators, from stored scores.

Scores and thresholds come from the re-validation harness in legacy mode (ensembles refit bit-exactly
from stored member scores; single models on raw scores with their F0.5 validation threshold) and are
checked against reports/results_existing_legacy.json. Output: reports/figure_data/*.csv.

usage (working directory = main repository):
    python /home/sempai/Projects/vm-dev/report/figure_data.py reports/figure_data
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from evaluation import metrics as M
from evaluation import revalidate as R
from evaluation.families import WHITE

MODELS = [  # (figure label, harness spec)
    ("Ensemble e_8_1 (retrospective)", {"id": "e_8_1", "kind": "ensemble", "config": "models/ensemble/ensemble_v8_nc_replace.json"}),
    ("Ensemble e_7_0 (before node statistics)", {"id": "e_7_0", "kind": "ensemble", "config": "models/ensemble/ensemble_v7_f5.json"}),
    ("Ensemble e_6_1 (as-of so far)", {"id": "e_6_1", "kind": "ensemble", "config": "models/ensemble/ensemble_v7_f4a.json"}),
    ("GINE", {"id": "gine_v_12_0", "kind": "single", "hyperparams": "models/gnn/gine/hyperparams_v8_nc.json", "member_kind": "gnn"}),
    ("SAGE+AE", {"id": "sage_ae_v_12_0", "kind": "single", "hyperparams": "models/gnn/encoder/hyperparams_v8_nc.json",
                 "member_kind": "gnn"}),
    ("Tree model v5", {"id": "tab_v5_v_11_0", "kind": "single", "hyperparams": "models/tabular/hyperparams_v7_f5.json",
                       "member_kind": "tabular"}),
    ("Tree model v1", {"id": "tab_v1_v_7_0", "kind": "single", "hyperparams": "models/tabular/hyperparams_v4.json",
                       "member_kind": "tabular"}),
]
RECALL_LEVELS = np.round(np.arange(0.02, 1.0001, 0.02), 2)


def write(path, header, rows):
    with open(path, "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(header)
        w.writerows(rows)


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stored = json.loads(Path("reports/results_existing_legacy.json").read_text())["models"]
    loaded, names, labels = {}, None, None
    for label, spec in MODELS:
        model = R.ensemble_model(spec, "legacy") if spec["kind"] == "ensemble" else R.single_model(spec)
        if names is None:
            names, labels = model.names["test"], model.labels["test"]
        assert model.names["test"] == names
        if spec["id"] in stored:  # consistency with the harness run
            assert abs(stored[spec["id"]]["threshold"] - model.threshold) < 1e-12, spec["id"]
        loaded[label] = model
    meta = R.load_graph_meta("runs/graph_meta.npz")
    test = R.split_data("test", names, labels, meta, ())
    y = test.y
    whites, anomalies = int((y == 0).sum()), int(y.sum())

    # Figure 6: precision-recall curves
    rows = []
    for label, model in loaded.items():
        s = model.scores["test"]
        p, r, _ = precision_recall_curve(y, s)
        ap = M.ap(y, s)
        rows += [(label, float(level), float(p[r >= level].max()), ap) for level in RECALL_LEVELS]
    write(out / "fig6_pr_curves.csv", ["model", "recall", "precision", "model_ap"], rows)

    # Figure 7: recall at the 10 coded false-alarm rates (C27)
    rows = []
    for label, model in loaded.items():
        rates = M.recall_at_false_alarm_rates(y, model.scores["test"])
        rows += [(label, float(rate), rec, int(round(float(rate) * whites))) for rate, rec in rates.items()]
    write(out / "fig7_recall_at_far.csv", ["model", "false_alarm_rate", "recall", "false_alarms_at_rate"], rows)

    # Figure 8 (paper): confusion matrices at each model's own validation threshold
    rows = []
    for label, model in loaded.items():
        at = M.rates_at(y, model.scores["test"], model.threshold)
        tp, fp = int(at["true_positives"]), int(at["false_positives"])
        rows.append((label, model.threshold, tp, fp, anomalies - tp, whites - fp, at["precision"], at["recall"],
                     at["false_alarm_rate"]))
    write(out / "fig8_confusion_matrices.csv",
          ["model", "threshold", "tp", "fp", "fn", "tn", "precision", "recall", "false_alarm_rate"], rows)

    # family recall (12 largest test families) and the ensemble's gains (paper Figure 10)
    fams = test.families
    top = [f for f, _ in Counter(fams[y == 1]).most_common(12)]
    rec = {label: {f: float((model.scores["test"][fams == f] >= model.threshold).mean()) for f in top}
           for label, model in loaded.items()}
    rows = [(f, int((fams == f).sum()), label, rec[label][f]) for f in top for label in loaded]
    write(out / "fig8_family_recall.csv", ["family", "test_graphs", "model", "recall_at_own_threshold"], rows)
    write(out / "fig10_family_recall.csv", ["family", "test_graphs", "model", "recall_at_own_threshold"], rows)
    ens = "Ensemble e_8_1 (retrospective)"
    rows = []
    for f in top:
        best_nets = max(rec["GINE"][f], rec["SAGE+AE"][f])
        best_fig = max(rec["GINE"][f], rec["Tree model v5"][f])
        rows.append((f, int((fams == f).sum()), rec[ens][f], rec["GINE"][f], rec["SAGE+AE"][f], rec["Tree model v5"][f],
                     rec[ens][f] - best_nets, rec[ens][f] - best_fig, rec[ens][f] - rec["Ensemble e_7_0 (before node statistics)"][f]))
    write(out / "fig10_recall_gains.csv",
          ["family", "test_graphs", "recall_e_8_1", "recall_gine", "recall_sage_ae", "recall_tree_v5",
           "gain_vs_best_network", "gain_vs_best_of_gine_tree_v5", "gain_vs_e_7_0"], rows)

    # Figure 9: score distribution of e_8_1 with both thresholds
    model = loaded[ens]
    s = model.scores["test"]
    edges = np.linspace(0, 1, 21)
    hw, _ = np.histogram(s[y == 0], bins=edges)
    ha, _ = np.histogram(s[y == 1], bins=edges)
    rows = [(float(edges[i]), float(edges[i + 1]), int(hw[i]), int(ha[i]), model.threshold, model.review_threshold)
            for i in range(20)]
    write(out / "fig9_score_distribution.csv", ["lo", "hi", "whites", "anomalies", "tau_flag", "tau_review"], rows)

    # calibration and base-rate curves (ensembles)
    rows, base_rows = [], []
    for label, model in loaded.items():
        if model.kind != "ensemble":
            continue
        s = model.scores["test"]
        table = M.calibration_table(y, s)
        rows += [(label, b["lo"], b["hi"], b["graphs"], b["mean_score"], b["anomaly_rate"], M.brier(y, s),
                  table["expected_calibration_error"]) for b in table["bins"]]
        flag = M.rates_at(y, s, model.threshold)
        both = M.rates_at(y, s, model.review_threshold)
        for pi in np.round(np.concatenate([np.arange(0.001, 0.01, 0.001), np.arange(0.01, 0.0501, 0.005)]), 4):
            p_flag = M.precision_at_base_rate(flag["recall"], flag["false_alarm_rate"], (pi,))[str(pi)]
            p_both = M.precision_at_base_rate(both["recall"], both["false_alarm_rate"], (pi,))[str(pi)]
            base_rows.append((label, float(pi), p_flag, p_both, flag["recall"], flag["false_alarm_rate"], both["recall"],
                              both["false_alarm_rate"]))
    write(out / "calibration.csv", ["model", "lo", "hi", "graphs", "mean_score", "anomaly_rate", "brier", "ece"], rows)
    write(out / "base_rate_precision.csv", ["model", "base_rate", "precision_flag", "precision_flag_or_review", "recall_flag",
                                            "far_flag", "recall_flag_or_review", "far_flag_or_review"], base_rows)
    (out / "README.md").write_text(
        "Figure data for the retrospective result (e_8_1) and existing comparators, from stored scores via the "
        "re-validation harness in legacy mode (report/figure_data.py). Thresholds are each model's own validation "
        "F0.5 threshold; ensembles also have tau_r (review band, OOF recall 0.9). Paper Figure 8 = "
        "fig8_confusion_matrices.csv; Figure 10 = fig10_family_recall.csv / fig10_recall_gains.csv "
        "(fig8_family_recall.csv is the same table under the requested name). The fresh-address result is added "
        "when it exists.\n")
    print(json.dumps({"files": sorted(p.name for p in out.iterdir()),
                      "e_8_1": {"tau": loaded[ens].threshold, "tau_r": loaded[ens].review_threshold,
                                "brier": M.brier(y, loaded[ens].scores["test"])}}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "reports/figure_data")

"""Era probe (plan §8.5): how much of each graph's year the inputs and scores carry.

A. Scores (stored, legacy harness): correlation of final scores with year_med among test whites;
   AP within calendar-year strata (floor(year_med)) for e_8_1, e_7_0, e_6_1, GINE, SAGE+AE (+ trees).
B. Features: gradient-boosting regressor predicting year_med from each tabular set (v1-v5, v4a), trained on
   the train split, evaluated on test (R^2, MAE, accuracy of the predicted era bin), overall and among
   whites. Feature matrices: /mnt/mydrive/validation-model/paper_run/features/<set>_<split>.npz (meta pass).
   Time columns (year_*, span, weekday, frac_after_2019) are excluded from the probe inputs, as from the models.

usage (working directory = main repository):
    python /home/sempai/Projects/vm-dev/report/era_probe.py reports/era_probe.json [--scores-only]
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from evaluation import metrics as M
from evaluation import revalidate as R

FEATURES = Path("/mnt/mydrive/validation-model/paper_run/features")
SETS = ("v1", "v2", "v3", "v4", "v4a", "v5")
TIME = ("year_first", "year_last", "year_med", "span_days", "hold_days", "frac_after_2019", "weekday_frac")
MODELS = [
    {"id": "e_8_1", "kind": "ensemble", "config": "models/ensemble/ensemble_v8_nc_replace.json"},
    {"id": "e_7_0", "kind": "ensemble", "config": "models/ensemble/ensemble_v7_f5.json"},
    {"id": "e_6_1", "kind": "ensemble", "config": "models/ensemble/ensemble_v7_f4a.json"},
    {"id": "gine_v_12_0", "kind": "single", "hyperparams": "models/gnn/gine/hyperparams_v8_nc.json", "member_kind": "gnn"},
    {"id": "sage_ae_v_12_0", "kind": "single", "hyperparams": "models/gnn/encoder/hyperparams_v8_nc.json", "member_kind": "gnn"},
    {"id": "tab_v5_v_11_0", "kind": "single", "hyperparams": "models/tabular/hyperparams_v7_f5.json", "member_kind": "tabular"},
    {"id": "tab_v4a_v_10_2", "kind": "single", "hyperparams": "models/tabular/hyperparams_v7_f4a.json", "member_kind": "tabular"},
    {"id": "tab_v3_v_8_0", "kind": "single", "hyperparams": "models/tabular/hyperparams_v5_f3.json", "member_kind": "tabular"},
]


def score_part(meta):
    out = {}
    for spec in MODELS:
        model = R.ensemble_model(spec, "legacy") if spec["kind"] == "ensemble" else R.single_model(spec)
        data = R.split_data("test", model.names["test"], model.labels["test"], meta, ())
        y, s, years = data.y, model.scores["test"], data.year_med
        white = (y == 0) & ~np.isnan(years)
        logit = R.logit(s)
        strata = M.ap_by_year(y, s, years)
        usable = {k: v for k, v in strata.items() if v["anomalies"] >= 10 and v["graphs"] - v["anomalies"] >= 10}
        out[spec["id"]] = {
            "whites": int(white.sum()),
            "pearson_score_year_whites": float(np.corrcoef(s[white], years[white])[0, 1]),
            "pearson_logit_year_whites": float(np.corrcoef(logit[white], years[white])[0, 1]),
            "spearman_score_year_whites": float(spearmanr(s[white], years[white]).statistic),
            "ap": M.ap(y, s), "era_neutral_ap": M.era_neutral(y, s, data.era_bins)["average_precision"],
            "ap_by_year": strata,
            "mean_ap_over_years_with_10_each": float(np.mean([v["ap"] for v in usable.values()])) if usable else None,
            "years_used_for_mean": sorted(usable)}
        print(f"{spec['id']:16s} r(score, year | whites) {out[spec['id']]['pearson_score_year_whites']:+.3f} "
              f"rho {out[spec['id']]['spearman_score_year_whites']:+.3f}  mean within-year AP "
              f"{out[spec['id']]['mean_ap_over_years_with_10_each']:.3f}")
    return out


def load(set_name, split, meta_index, meta):
    z = np.load(FEATURES / f"{set_name}_{split}.npz", allow_pickle=False)
    columns = [str(c) for c in z["columns"]]
    keep = [i for i, c in enumerate(columns) if c not in TIME]
    x = z["X"][:, keep]
    idx = np.array([meta_index[n] for n in z["names"].tolist()])
    return x, meta["year_med"][idx].astype(np.float64), meta["label"][idx], [columns[i] for i in keep]


def feature_part(meta):
    index = {g: i for i, g in enumerate(meta["graph_id"].tolist())}
    out = {}
    for set_name in SETS:
        started = time.time()
        x_tr, yr_tr, lab_tr, cols = load(set_name, "train", index, meta)
        x_te, yr_te, lab_te, _ = load(set_name, "test", index, meta)
        ok_tr, ok_te = ~np.isnan(yr_tr), ~np.isnan(yr_te)
        model = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.1, max_leaf_nodes=63, early_stopping=True,
                                              validation_fraction=0.1, n_iter_no_change=20, random_state=42)
        model.fit(x_tr[ok_tr], yr_tr[ok_tr])
        pred = model.predict(x_te[ok_te])
        truth, labels = yr_te[ok_te], lab_te[ok_te]
        bins_true, bins_pred = M.era_bins(truth), M.era_bins(pred)
        majority = np.bincount(M.era_bins(yr_tr[ok_tr]) + 1).argmax() - 1
        row = {"columns": len(cols), "iterations": int(model.n_iter_),
               "r2": float(r2_score(truth, pred)), "mae_years": float(mean_absolute_error(truth, pred)),
               "era_bin_accuracy": float((bins_true == bins_pred).mean()),
               "era_bin_accuracy_majority_baseline": float((bins_true == majority).mean())}
        for name, mask in (("whites", labels == 0), ("anomalies", labels == 1)):
            row[f"r2_{name}"] = float(r2_score(truth[mask], pred[mask]))
            row[f"mae_{name}"] = float(mean_absolute_error(truth[mask], pred[mask]))
            row[f"era_bin_accuracy_{name}"] = float((bins_true[mask] == bins_pred[mask]).mean())
        row["seconds"] = round(time.time() - started, 1)
        out[set_name] = row
        print(f"{set_name:4s} R2 {row['r2']:.3f} (whites {row['r2_whites']:.3f})  MAE {row['mae_years']:.2f} y  "
              f"bin acc {row['era_bin_accuracy']:.3f} (majority {row['era_bin_accuracy_majority_baseline']:.3f})  {row['seconds']} s")
    return out


def main(out, scores_only=False):
    meta = R.load_graph_meta("runs/graph_meta.npz")
    path = Path(out)
    result = json.loads(path.read_text()) if path.exists() else {}
    result["definition"] = {"year": "year_med (fractional year of the median transaction time), strata = floor(year_med)",
                            "era_bin": "evaluation.time_match.YEAR_BINS", "probe": "HistGradientBoostingRegressor, train -> test",
                            "excluded_columns": list(TIME)}
    result["scores"] = score_part(meta)
    if not scores_only:
        result["features"] = feature_part(meta)
        result["pending"] = ["aggregated node statistics (tip vs as-of) as probe inputs: needs a pass over node_chain*_v1.npy"]
    else:
        result.setdefault("pending", []).append("feature probe (waits for the exact as-of pass to free the HDD)")
    path.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "reports/era_probe.json", "--scores-only" in sys.argv)

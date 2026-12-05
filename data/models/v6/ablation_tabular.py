"""Why did the v6 tabular models get worse? Fit one fixed tabular model (the best v5 v_8_0 setting)
on subsets of split_v6/train and score the unchanged split_v4 test.

Variants: base (split_v4 train only), +capped, +cospend, +cospend at weight 0.3, +all.
Also scores the new graphs with the v5 model (v_8_0): if co-spend neighbours look white
to it, their labels contradict what the reported addresses look like.
Output: data/models/v6/ablation_tabular.json
"""
import json
import logging
import pickle
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, ".")
from evaluation.families import WHITE, category_of, family_report
from models.gnn.gat.hyperparams import GatHyperParams
from models.gnn.gat.train_gat import cached_dataset, graph_cache
from models.tabular.features import feature_table, to_matrix

PARAMS = {"learning_rate": 0.05, "max_leaf_nodes": 63, "l2_regularization": 3.0, "min_samples_leaf": 100,
          "max_features": 0.5}
CATEGORIES = ["ransomware", "scam", "extortion", "illicit_service", "ransomware_reported", "theft", "sanctions",
              "terrorism"]


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("ablation")
    hp = GatHyperParams("models/tabular/hyperparams_v6_f3.json")
    encoder = LabelEncoder().fit(["anomaly", "white"])
    cache = graph_cache(hp, logger)
    data = {n: cached_dataset(hp, getattr(hp.dataset, n), encoder, logger, cache) for n in ("train", "valid", "test")}
    rows = {n: feature_table(d, logger=logger, feature_set="v3") for n, d in data.items()}
    report = json.load(open("/mnt/mydrive/validation-model/v2/split_v6/split_v6_report.json"))
    origin = {a: o for a, (o, _) in report["added_addresses"].items()}
    train = data["train"]
    org = np.array([origin.get(key[0], "base") for key in train.keys])
    x_tr, _ = to_matrix(rows["train"], False, "v3")
    y_tr = np.array([raw != WHITE for raw in train.raw_labels], dtype=int)
    x_va, _ = to_matrix(rows["valid"], False, "v3")
    y_va = np.array([raw != WHITE for raw in data["valid"].raw_labels], dtype=int)
    x_te, _ = to_matrix(rows["test"], False, "v3")
    raw_te = data["test"].raw_labels
    y_te = np.array([raw != WHITE for raw in raw_te], dtype=int)
    cat_te = np.array([category_of(raw) for raw in raw_te])
    out = {"train_counts": {o: int((org == o).sum()) for o in ("base", "cospend", "capped")}}

    v5 = pickle.load(open("data/models/v5/tabular/v_8_0/model.pkl", "rb"))
    s_tr = v5.estimator.predict_proba(x_tr)[:, 1]
    cat_tr = np.array([category_of(raw) for raw in train.raw_labels])
    look = {}
    for o in ("base", "cospend", "capped"):
        for c in CATEGORIES:
            m = (org == o) & (cat_tr == c) & (y_tr == 1)
            if m.sum() >= 20:
                look[f"{o}/{c}"] = {"n": int(m.sum()), "median_v5_score": float(np.median(s_tr[m])),
                                    "share_below_0.5": float((s_tr[m] < 0.5).mean())}
    look["base/white"] = {"n": int(((org == "base") & (y_tr == 0)).sum()),
                          "median_v5_score": float(np.median(s_tr[(org == "base") & (y_tr == 0)]))}
    out["v5_scores_of_train_graphs"] = look
    logger.info("v5 scores of train graphs: %s", json.dumps(look, indent=1))

    variants = {"base": {"base": 1.0}, "base+capped": {"base": 1.0, "capped": 1.0},
                "base+cospend": {"base": 1.0, "cospend": 1.0}, "base+cospend_w0.3": {"base": 1.0, "cospend": 0.3},
                "all": {"base": 1.0, "cospend": 1.0, "capped": 1.0}}
    out["variants"] = {}
    for name, weights_by_origin in variants.items():
        m = np.isin(org, list(weights_by_origin))
        y = y_tr[m]
        w = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (1 - y).sum()))
        w = w * np.array([weights_by_origin[o] for o in org[m]])
        est = HistGradientBoostingClassifier(max_iter=2000, early_stopping=True, validation_fraction=0.1,
                                             n_iter_no_change=50, random_state=42, **PARAMS)
        est.fit(x_tr[m], y, sample_weight=w)
        s = est.predict_proba(x_te)[:, 1]
        fam = family_report(raw_te, s, 0.5, ("Cerber", "Locky"), 10)
        per_cat = {}
        for c in CATEGORIES:
            sub = (cat_te == c) | (y_te == 0)
            if (cat_te == c).sum():
                per_cat[c] = float(average_precision_score((cat_te[sub] == c).astype(int), s[sub]))
        out["variants"][name] = {
            "train": int(m.sum()), "anomalies": int(y.sum()), "iterations": int(est.n_iter_),
            "valid_ap": float(average_precision_score(y_va, est.predict_proba(x_va)[:, 1])),
            "test_auc": float(roc_auc_score(y_te, s)), "test_ap": fam["ap"],
            "test_ap_without_dominant": fam["ap_without_dominant"], "test_macro_ap": fam["macro_ap"],
            "test_ap_by_category": per_cat}
        logger.info("%s: %s", name, json.dumps(out["variants"][name]))
        json.dump(out, open("data/models/v6/ablation_tabular.json", "w"), indent=2)


if __name__ == "__main__":
    main()

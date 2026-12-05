"""White reweighting ablation with the fixed best v5 tabular setting (features v3, split_v4).

e_4_0's false alarms come from random whites (0.90%, worst for 2020-2022), almost none from
exchange customers (0.30%), yet exchange customers are ~30% of the train whites. Each variant
rescales white sample weights (total white weight unchanged, so the class balance is too) and
scores the unchanged test set. Threshold: F0.5 on validation, as the ensemble uses.
Output: data/models/v7/ablation_white_weights.json
"""
import json
import logging
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, ".")
from evaluation.families import WHITE, family_report
from models.gnn.gat.hyperparams import GatHyperParams
from models.gnn.gat.threshold import choose_threshold
from models.gnn.gat.train_gat import cached_dataset, graph_cache
from models.tabular.features import feature_table, to_matrix

PARAMS = {"learning_rate": 0.05, "max_leaf_nodes": 63, "l2_regularization": 3.0, "min_samples_leaf": 100,
          "max_features": 0.5}
YEAR_BINS = [0, 2013, 2016, 2018, 2019, 2020, 2021, 2022, 2023, 9999]


def white_types(dataset, hard_whites):
    return np.array(["anomaly" if raw != WHITE else hard_whites.get(key[0], "random_white")
                     for key, raw in zip(dataset.keys, dataset.raw_labels)])


def year_bins(rows):
    years = np.array([row.get("year_med", np.nan) for row in rows], dtype=float)
    return np.digitize(np.nan_to_num(years, nan=2015.0), YEAR_BINS)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("white-weights")
    hp = GatHyperParams("models/tabular/hyperparams_v5_f3.json")
    encoder = LabelEncoder().fit(["anomaly", "white"])
    cache = graph_cache(hp, logger)
    data = {n: cached_dataset(hp, getattr(hp.dataset, n), encoder, logger, cache) for n in ("train", "valid", "test")}
    rows = {n: feature_table(d, logger=logger, feature_set="v3") for n, d in data.items()}
    hard = {r["address"]: r["white_category"] for r in json.load(open("data/external/hard_whites_v3.json"))["labels"]}
    x, y, types, years = {}, {}, {}, {}
    for n, d in data.items():
        x[n], _ = to_matrix(rows[n], False, "v3")
        y[n] = np.array([raw != WHITE for raw in d.raw_labels], dtype=int)
        types[n] = white_types(d, hard)
        years[n] = year_bins(rows[n])
    raw_te = data["test"].raw_labels
    w_tr = y["train"] == 0
    excust, rnd = types["train"] == "exchange_customer", types["train"] == "random_white"
    recent = rnd & np.isin(years["train"], [YEAR_BINS.index(2020) + 1, YEAR_BINS.index(2021) + 1,
                                            YEAR_BINS.index(2022) + 1])

    def match_valid(by_type=True):
        """Importance weights so the train whites' (type, year bin) mix matches validation's."""
        def cells(n):
            mask = y[n] == 0
            t = types[n] if by_type else np.full(len(y[n]), "w")
            return np.array([f"{a}|{b}" for a, b in zip(t, years[n])]), mask
        c_tr, m_tr = cells("train")
        c_va, m_va = cells("valid")
        p_va = {c: n / m_va.sum() for c, n in zip(*np.unique(c_va[m_va], return_counts=True))}
        p_tr = {c: n / m_tr.sum() for c, n in zip(*np.unique(c_tr[m_tr], return_counts=True))}
        ratio = np.array([min(5.0, p_va.get(c, 0.0) / p_tr[c]) if m else 1.0 for c, m in zip(c_tr, m_tr)])
        return np.where(ratio > 0, ratio, 0.2)  # cells missing from validation keep a small weight

    variants = {
        "base": np.ones(len(y["train"])),
        "excust_x0.5": np.where(excust, 0.5, 1.0),
        "excust_x0.25": np.where(excust, 0.25, 1.0),
        "excust_x0": np.where(excust, 0.0, 1.0),
        "recent_random_x2": np.where(recent, 2.0, 1.0),
        "excust_x0.5_recent_x2": np.where(excust, 0.5, 1.0) * np.where(recent, 2.0, 1.0),
        "match_valid_year": match_valid(by_type=False),
        "match_valid_type_year": match_valid(by_type=True),
    }
    out = {"train_whites": {t: int((types["train"] == t).sum()) for t in np.unique(types["train"])},
           "valid_whites": {t: int((types["valid"] == t).sum()) for t in np.unique(types["valid"])},
           "test_whites": {t: int((types["test"] == t).sum()) for t in np.unique(types["test"])},
           "variants": {}}
    yt = y["train"]
    for name, factor in variants.items():
        factor = np.where(w_tr, factor, 1.0)
        factor[w_tr] *= w_tr.sum() / factor[w_tr].sum()  # total white weight unchanged
        weights = np.where(yt == 1, len(yt) / (2 * yt.sum()), len(yt) / (2 * (1 - yt).sum())) * factor
        keep = weights > 0
        est = HistGradientBoostingClassifier(max_iter=2000, early_stopping=True, validation_fraction=0.1,
                                             n_iter_no_change=50, random_state=42, **PARAMS)
        est.fit(x["train"][keep], yt[keep], sample_weight=weights[keep])
        s_va = est.predict_proba(x["valid"])[:, 1]
        s_te = est.predict_proba(x["test"])[:, 1]
        thr = choose_threshold(y["valid"], s_va, "f0.5")["chosen"]["threshold"]
        fam = family_report(raw_te, s_te, thr, ("Cerber", "Locky"), 10)
        flagged = s_te >= thr
        result = {"valid_ap": float(average_precision_score(y["valid"], s_va)),
                  "test_auc": float(roc_auc_score(y["test"], s_te)), "test_ap": fam["ap"],
                  "test_ap_without_dominant": fam["ap_without_dominant"], "test_macro_ap": fam["macro_ap"],
                  "threshold": float(thr), "recall": float(flagged[y["test"] == 1].mean()),
                  "precision": float(y["test"][flagged].mean()) if flagged.any() else float("nan"),
                  "false_alarm_rate": fam["false_alarm_rate"]}
        for t in ("random_white", "exchange_customer"):
            m = types["test"] == t
            sub = m | (y["test"] == 1)
            result[f"fa_{t}"] = float(flagged[m].mean())
            result[f"ap_vs_{t}"] = float(average_precision_score(y["test"][sub], s_te[sub]))
        m = (types["test"] == "random_white") & np.isin(years["test"], [6, 7, 8])
        result["fa_random_2020_2022"] = float(flagged[m].mean())
        out["variants"][name] = result
        logger.info("%s: %s", name, json.dumps(result))
        json.dump(out, open("data/models/v7/ablation_white_weights.json", "w"), indent=2)


if __name__ == "__main__":
    main()

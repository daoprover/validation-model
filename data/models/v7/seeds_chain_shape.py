"""Is the gain of the extra chain features above seed noise? (v7e follow-up)

ablation_chain_shape.py (one seed): rate, lifetime and receive share each add about +0.002 AP over
tip degree, the degree-shape group does not help. Here: seeds 42/43/44 for
    degree, rlr (degree + rate + lifetime + receive share), all (rlr + shape),
plus the fingerprint control for rlr (extra features rounded to 0.5 / 0.1).
The per-graph feature values are cached in data/models/v7/chain_shape_features.npz.
Output: data/models/v7/seeds_chain_shape.json
"""
import json
import logging
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, ".")
sys.path.insert(0, "data/models/v7")
from ablation_chain_degree import degree_aggregate, degree_features
from ablation_chain_shape import shape_aggregate, shape_features
from ablation_counterparty import PARAMS, matrix
from evaluation.families import WHITE, family_report
from evaluation.time_match import time_matched_metrics
from models.gnn.gat.hyperparams import GatHyperParams
from models.gnn.gat.train_gat import cached_dataset, graph_cache
from models.tabular.features import feature_table, to_matrix

CACHE = "data/models/v7/chain_shape_features.npz"


def features(logger):
    """(stems, {group: {name: values}}) with groups degree, rate, life, recv, shape; cached."""
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=False)
        groups = {}
        for group, name, column in zip(z["groups"].tolist(), z["names"].tolist(), z["values"].T):
            groups.setdefault(group, {})[name] = column.astype(float)
        return z["stems"].tolist(), groups
    stems, agg = shape_aggregate(logger)
    groups = shape_features(agg)
    stems_full, agg_full = degree_aggregate(logger)
    if stems_full != stems:
        raise ValueError("aggregates are not aligned")
    groups = {"degree": degree_features(agg_full), **groups}
    flat = [(g, n, v) for g, feats in groups.items() for n, v in feats.items()]
    np.savez(CACHE, stems=np.array(stems), groups=np.array([g for g, _, _ in flat]),
             names=np.array([n for _, n, _ in flat]), values=np.stack([v for _, _, v in flat], axis=1).astype(np.float32))
    return stems, groups


def fit(x, y, x_test, seed):
    w = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (1 - y).sum()))
    est = HistGradientBoostingClassifier(max_iter=2000, early_stopping=True, validation_fraction=0.1,
                                         n_iter_no_change=50, random_state=seed, **PARAMS)
    est.fit(x, y, sample_weight=w)
    return est.predict_proba(x_test)[:, 1]


def coarse(feats):
    return {k: np.round(v, 1) if k.endswith(("_share", "_frac")) else np.round(v * 2) / 2 for k, v in feats.items()}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("chain-shape-seeds")
    out_path = "data/models/v7/seeds_chain_shape.json"
    hp = GatHyperParams("models/tabular/hyperparams_v5_f3.json")
    encoder = LabelEncoder().fit(["anomaly", "white"])
    cache = graph_cache(hp, logger)
    data = {s: cached_dataset(hp, getattr(hp.dataset, s), encoder, logger, cache) for s in ("train", "test")}
    rows = {s: feature_table(d, logger=logger, feature_set="v3") for s, d in data.items()}
    x_base = {s: to_matrix(rows[s], False, "v3")[0] for s in data}
    timed = to_matrix(rows["test"], True, "v3")
    year_te = timed[0][:, timed[1].index("year_med")]
    raw = {s: list(data[s].raw_labels) for s in data}
    y = {s: np.array([l != WHITE for l in raw[s]], dtype=int) for s in data}
    names = {s: [k[0] for k in data[s].keys] for s in data}

    stems, groups = features(logger)
    position = {s: i for i, s in enumerate(stems)}
    order = {s: np.array([position[a] for a in names[s]]) for s in data}
    rlr = {**groups["rate"], **groups["life"], **groups["recv"]}
    variants = (("degree", groups["degree"]), ("rlr", {**groups["degree"], **rlr}),
                ("all", {**groups["degree"], **rlr, **groups["shape"]}),
                ("rlr_coarse", {**groups["degree"], **coarse(rlr)}))
    out = {}
    for name, feats in variants:
        x = {s: np.hstack([x_base[s], matrix(feats, order[s])[0]]) for s in data}
        runs = []
        for seed in (42, 43, 44):
            s_te = fit(x["train"], y["train"], x["test"], seed)
            fam = family_report(raw["test"], s_te, 0.5, ("Cerber", "Locky"), 10)
            tm = time_matched_metrics(y["test"], s_te, year_te)
            runs.append({"ap": float(fam["ap"]), "auc": float(roc_auc_score(y["test"], s_te)),
                         "ap_without_dominant": float(fam["ap_without_dominant"]), "macro_ap": float(fam["macro_ap"]),
                         "tm_ap": tm["average_precision"], "tm_auc": tm["roc_auc"]})
        out[name] = {"features": int(x["train"].shape[1]), "runs": runs,
                     **{f"{k}_mean": float(np.mean([r[k] for r in runs])) for k in runs[0]},
                     **{f"{k}_std": float(np.std([r[k] for r in runs], ddof=1)) for k in runs[0]}}
        logger.info("%s: %s", name, json.dumps({k: round(v, 4) for k, v in out[name].items() if k != "runs"}))
        json.dump(out, open(out_path, "w"), indent=2)
    logger.info("done")


if __name__ == "__main__":
    main()

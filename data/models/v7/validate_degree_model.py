"""Is the chain-degree gain a real, general signal? Model-side checks (v7b validation).

Degree features could still cheat by fingerprinting: the exact degree of a campaign's collector
address is identical for every graph paying to it, so a tree can memorise the address through the
value. Checks, all with the fixed v5 tabular params:
1. seeds 42/43/44 for base and degree (is the gain above seed noise?);
2. coarse: logs rounded to 0.5 and shares to 0.1 (kills exact-value fingerprints);
3. no_max: without the max-degree features (the most fingerprint-prone);
4. no_overlap: AP on test graphs that share no counterparty with any train graph;
5. family hold-out: a family leaves train; AP of that family against whites, base vs degree;
6. permutation importance of each degree feature on test AP.
Set DEGREE_KIND=asof to validate the as-of-graph-time features instead (needs the span pass), or
DEGREE_KIND=activity for the activity features of feature set v5 (then "base" is v3 + tip degree).
Output: data/models/v7/validate_degree_model[_asof].json
"""
import json
import logging
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, ".")
sys.path.insert(0, "data/models/v7")
from ablation_chain_degree import degree_aggregate, degree_features
from ablation_counterparty import PARAMS, chunk_paths, matrix
from evaluation.families import WHITE, family_of, family_report
from hub_leak_check import hub_table
from models.gnn.gat.hyperparams import GatHyperParams
from models.gnn.gat.train_gat import cached_dataset, graph_cache
from models.tabular.features import feature_table, to_matrix

KIND = os.environ.get("DEGREE_KIND", "full")


def fit(x, y, x_eval, seed=42):
    w = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (1 - y).sum()))
    est = HistGradientBoostingClassifier(max_iter=2000, early_stopping=True, validation_fraction=0.1,
                                         n_iter_no_change=50, random_state=seed, **PARAMS)
    est.fit(x, y, sample_weight=w)
    return est, [est.predict_proba(e)[:, 1] for e in x_eval]


def coarse(feats):
    out = {}
    for name, values in feats.items():
        if name.endswith(("_frac", "_value", "_share")):
            out[name] = np.round(values, 1)
        else:
            out[name] = np.round(values * 2) / 2
    return out


def shared_with_train(train_names, test_names, logger):
    """Per test graph: number of counterparty rows whose address appears in any train graph."""
    hub_u, _ = hub_table(set(train_names), logger)
    shared = {}
    for path in chunk_paths():
        if not path.rsplit("/", 1)[1].startswith("test_"):
            continue
        z = np.load(path)
        n = len(z["stems"])
        gidx = np.repeat(np.arange(n), np.diff(z["offsets"]))
        h = z["hash"]
        k = np.minimum(np.searchsorted(hub_u, h), len(hub_u) - 1)
        counts = np.bincount(gidx, weights=hub_u[k] == h, minlength=n)
        shared.update(zip(z["stems"].tolist(), counts.tolist()))
    return np.array([shared[a] for a in test_names])


def summary(y, raw, scores):
    fam = family_report(raw, scores, 0.5, ("Cerber", "Locky"), 10)
    return {"ap": float(fam["ap"]), "auc": float(roc_auc_score(y, scores)),
            "ap_without_dominant": float(fam["ap_without_dominant"]), "macro_ap": float(fam["macro_ap"])}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("degree-validate")
    out_path = f"data/models/v7/validate_degree_model{'' if KIND == 'full' else '_' + KIND}.json"
    hp = GatHyperParams("models/tabular/hyperparams_v5_f3.json")
    encoder = LabelEncoder().fit(["anomaly", "white"])
    cache = graph_cache(hp, logger)
    data = {s: cached_dataset(hp, getattr(hp.dataset, s), encoder, logger, cache) for s in ("train", "valid", "test")}
    rows = {s: feature_table(d, logger=logger, feature_set="v3") for s, d in data.items()}
    x_base = {s: to_matrix(rows[s], False, "v3")[0] for s in data}
    raw = {s: list(data[s].raw_labels) for s in data}
    y = {s: np.array([l != WHITE for l in raw[s]], dtype=int) for s in data}
    names = {s: [k[0] for k in data[s].keys] for s in data}

    if KIND == "asof":
        from ablation_chain_asof import asof_aggregate, asof_features, block_times, year_to_unix
        times = np.maximum.accumulate(block_times(logger))
        graph_height = {}
        for s in data:
            timed, cols = to_matrix(rows[s], True, "v3")
            unix = year_to_unix(timed[:, cols.index("year_last")])
            height = np.searchsorted(times, unix, side="right") - 1.0
            height[np.isnan(unix)] = np.nan
            graph_height.update(zip(names[s], height.tolist()))
        stems, agg = asof_aggregate(graph_height, logger)
        feats = asof_features(agg)
    elif KIND == "activity":
        # Activity rate, lifetime and receive share on top of tip degree: here "base" is v3 + cd_*.
        from seeds_chain_shape import features
        stems, groups = features(logger)
        feats = {**groups["rate"], **groups["life"], **groups["recv"]}
    else:
        stems, agg = degree_aggregate(logger)
        feats = degree_features(agg)
    position = {s: i for i, s in enumerate(stems)}
    order = {s: np.array([position[a] for a in names[s]]) for s in data}
    if KIND == "activity":
        x_base = {s: np.hstack([x_base[s], matrix(groups["degree"], order[s])[0]]) for s in data}
    feature_names = sorted(feats)

    def with_feats(f):
        return {s: np.hstack([x_base[s], matrix(f, order[s])[0]]) for s in data}

    x_deg = with_feats(feats)
    out = {"kind": KIND, "seeds": {}, "variants": {}}

    def dump():
        json.dump(out, open(out_path, "w"), indent=2)

    models = {}
    for name, x in (("base", x_base), ("degree", x_deg)):
        runs = []
        for seed in (42, 43, 44):
            est, (s_te,) = fit(x["train"], y["train"], [x["test"]], seed)
            runs.append(summary(y["test"], raw["test"], s_te))
            if seed == 42:
                models[name] = (est, s_te)
        out["seeds"][name] = {"runs": runs, **{f"{k}_mean": float(np.mean([r[k] for r in runs])) for k in runs[0]},
                              **{f"{k}_std": float(np.std([r[k] for r in runs], ddof=1)) for k in runs[0]}}
        logger.info("seeds %s: AP %.4f ± %.4f, macro %.4f ± %.4f", name, out["seeds"][name]["ap_mean"],
                    out["seeds"][name]["ap_std"], out["seeds"][name]["macro_ap_mean"], out["seeds"][name]["macro_ap_std"])
        dump()

    for name, f in (("coarse", coarse(feats)), ("no_max", {k: v for k, v in feats.items() if "max_logd" not in k})):
        x = with_feats(f)
        _, (s_te,) = fit(x["train"], y["train"], [x["test"]])
        out["variants"][name] = summary(y["test"], raw["test"], s_te)
        logger.info("%s: %s", name, json.dumps(out["variants"][name]))
        dump()

    shared = shared_with_train(names["train"], names["test"], logger)
    none = shared == 0
    out["no_overlap"] = {"test_graphs": int(none.sum()), "anomalies": int(y["test"][none].sum()),
                         "whites": int((y["test"][none] == 0).sum()),
                         "share_of_anomalies": float(y["test"][none].sum() / y["test"].sum()),
                         "share_of_whites": float((y["test"][none] == 0).sum() / (y["test"] == 0).sum())}
    for name in ("base", "degree"):
        s_te = models[name][1]
        out["no_overlap"][name] = {"ap": float(average_precision_score(y["test"][none], s_te[none])),
                                   "auc": float(roc_auc_score(y["test"][none], s_te[none]))}
        out["no_overlap"][f"{name}_overlap"] = {"ap": float(average_precision_score(y["test"][~none], s_te[~none])),
                                                "auc": float(roc_auc_score(y["test"][~none], s_te[~none]))}
    logger.info("no_overlap: %s", json.dumps(out["no_overlap"]))
    dump()

    est, s_te = models["degree"]
    rng = np.random.default_rng(0)
    base_ap = average_precision_score(y["test"], s_te)
    importance = {}
    for j, name in enumerate(feature_names):
        x = x_deg["test"].copy()
        column = x_base["test"].shape[1] + j
        x[:, column] = rng.permutation(x[:, column])
        importance[name] = round(float(base_ap - average_precision_score(y["test"], est.predict_proba(x)[:, 1])), 4)
    out["permutation_ap_drop"] = dict(sorted(importance.items(), key=lambda kv: -kv[1]))
    logger.info("permutation AP drop: %s", json.dumps(out["permutation_ap_drop"]))
    dump()

    fam_tr = np.array([family_of(l) for l in raw["train"]])
    fam_te = np.array([family_of(l) for l in raw["test"]])
    test_counts = {f: int((fam_te == f).sum()) for f in set(fam_te) if f != WHITE}
    holdout = [f for f, c in sorted(test_counts.items(), key=lambda kv: -kv[1])
               if f not in ("Cerber", "Locky") and c >= 100][:6]
    out["holdout"] = {}
    for family in holdout:
        keep = fam_tr != family
        sub = (fam_te == family) | (y["test"] == 0)
        result = {"test_n": test_counts[family], "train_n_removed": int((~keep).sum())}
        for name, x in (("base", x_base), ("degree", x_deg)):
            _, (s,) = fit(x["train"][keep], y["train"][keep], [x["test"]])
            result[f"{name}_ap_vs_white"] = round(float(average_precision_score((fam_te[sub] == family).astype(int), s[sub])), 4)
        out["holdout"][family] = result
        logger.info("holdout %s: %s", family, json.dumps(result))
        dump()
    logger.info("done")


if __name__ == "__main__":
    main()

"""Is the chain-degree gain a proxy for graph age? (v7b control)

Degree counts a counterparty's activity up to block 975359, so counterparties of older graphs have
had more time to accumulate transactions, and labels differ by era. Two controls:
1. add the absolute time features (year_first/last/med, ...) to both models: if degree still adds
   AP over base+time, it is not just a time proxy;
2. score only test graphs whose median year is within the white sampling era (2013-2018), for the
   base and degree models of ablation_chain_degree (saved scores) and the +time models.
Output: data/models/v7/time_control_chain_degree.json
"""
import json
import logging
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, ".")
sys.path.insert(0, "data/models/v7")
from ablation_chain_degree import degree_aggregate, degree_features, evaluate
from ablation_counterparty import fit_score, matrix
from evaluation.families import WHITE
from models.gnn.gat.hyperparams import GatHyperParams
from models.gnn.gat.train_gat import cached_dataset, graph_cache
from models.tabular.features import feature_table, to_matrix

ERA = (2013.0, 2019.0)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("time-control")
    out_path = "data/models/v7/time_control_chain_degree.json"
    hp = GatHyperParams("models/tabular/hyperparams_v5_f3.json")
    encoder = LabelEncoder().fit(["anomaly", "white"])
    cache = graph_cache(hp, logger)
    data = {s: cached_dataset(hp, getattr(hp.dataset, s), encoder, logger, cache) for s in ("train", "valid", "test")}
    rows = {s: feature_table(d, logger=logger, feature_set="v3") for s, d in data.items()}
    timed = {s: to_matrix(rows[s], True, "v3") for s in data}
    x_time = {s: timed[s][0] for s in data}
    year = {s: x_time[s][:, timed[s][1].index("year_med")] for s in data}
    raw = {s: list(data[s].raw_labels) for s in data}
    y = {s: np.array([l != WHITE for l in raw[s]], dtype=int) for s in data}

    stems, agg = degree_aggregate(logger)
    position = {s: i for i, s in enumerate(stems)}
    order = {s: np.array([position[k[0]] for k in data[s].keys]) for s in data}
    feats = degree_features(agg)
    in_era = (year["test"] >= ERA[0]) & (year["test"] < ERA[1])
    out = {"era": ERA, "test_in_era": int(in_era.sum()), "anomalies_in_era": int(y["test"][in_era].sum()),
           "whites_in_era": int((y["test"][in_era] == 0).sum()), "variants": {}, "in_era": {}}
    logd_corr = {}
    for k in ("cd_sender_mean_logd", "cd_receiver_mean_logd"):
        v = feats[k][order["test"]]
        ok = ~np.isnan(v) & ~np.isnan(year["test"])
        logd_corr[k] = {c: round(float(np.corrcoef(v[ok & (y["test"] == c)], year["test"][ok & (y["test"] == c)])[0, 1]), 3)
                        for c in (0, 1)}
    out["corr_with_year_by_class"] = logd_corr
    logger.info("in era: %s; corr: %s", out["test_in_era"], logd_corr)

    def era_scores(s_te):
        sub = in_era
        return {"ap": float(average_precision_score(y["test"][sub], s_te[sub])),
                "auc": float(roc_auc_score(y["test"][sub], s_te[sub]))}

    for name in ("base", "degree"):
        s_te = np.load(f"data/models/v7/chain_degree_scores_{name}.npy")[0]
        out["in_era"][name] = era_scores(s_te)
    for name, extra in (("base_time", None), ("degree_time", feats)):
        x = {s: np.hstack([x_time[s], matrix(extra, order[s])[0]]) if extra else x_time[s] for s in data}
        est, (s_va, s_te) = fit_score(x["train"], y["train"], [x["valid"], x["test"]])
        out["variants"][name] = {"features": int(x["train"].shape[1]), **evaluate(est, y, raw, s_va, s_te)}
        out["in_era"][name] = era_scores(s_te)
        logger.info("%s: %s | in era %s", name, json.dumps(out["variants"][name]), out["in_era"][name])
        json.dump(out, open(out_path, "w"), indent=2)
    logger.info("in era: %s", json.dumps(out["in_era"]))
    logger.info("done")


if __name__ == "__main__":
    main()

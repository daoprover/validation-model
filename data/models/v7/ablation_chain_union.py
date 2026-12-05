"""Tip degree, as-of degree, or both? (v7d)

The tip degree (chain_degree.py) and the as-of degree (chain_span.py, ablation_chain_asof.py) are two
views of the same counterparties. Variants on top of the v3 base, fixed v5 tabular params:
    base, degree (cd_*), asof (ca_*), union (cd_* + ca_*), degree_age (cd_* + ca_*_mean_logage).
Each is reported with the plain and the time-matched test metrics (whites reweighted to the
anomalies' year distribution), which is the era-neutral yardstick of the project.
Output: data/models/v7/ablation_chain_union.json
"""
import json
import logging
import sys

import numpy as np
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, ".")
sys.path.insert(0, "data/models/v7")
from ablation_chain_asof import asof_aggregate, asof_features, block_times, year_to_unix
from ablation_chain_degree import degree_aggregate, degree_features, evaluate
from ablation_counterparty import fit_score, matrix
from evaluation.families import WHITE
from evaluation.time_match import time_matched_metrics
from models.gnn.gat.hyperparams import GatHyperParams
from models.gnn.gat.train_gat import cached_dataset, graph_cache
from models.tabular.features import feature_table, to_matrix


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("chain-union")
    out_path = "data/models/v7/ablation_chain_union.json"
    hp = GatHyperParams("models/tabular/hyperparams_v5_f3.json")
    encoder = LabelEncoder().fit(["anomaly", "white"])
    cache = graph_cache(hp, logger)
    data = {s: cached_dataset(hp, getattr(hp.dataset, s), encoder, logger, cache) for s in ("train", "valid", "test")}
    rows = {s: feature_table(d, logger=logger, feature_set="v3") for s, d in data.items()}
    x_base = {s: to_matrix(rows[s], False, "v3")[0] for s in data}
    timed = {s: to_matrix(rows[s], True, "v3") for s in data}
    raw = {s: list(data[s].raw_labels) for s in data}
    y = {s: np.array([l != WHITE for l in raw[s]], dtype=int) for s in data}
    names = {s: [k[0] for k in data[s].keys] for s in data}
    year_te = timed["test"][0][:, timed["test"][1].index("year_med")]

    times = np.maximum.accumulate(block_times(logger))
    graph_height = {}
    for s in data:
        unix = year_to_unix(timed[s][0][:, timed[s][1].index("year_last")])
        height = np.searchsorted(times, unix, side="right") - 1.0
        height[np.isnan(unix)] = np.nan
        graph_height.update(zip(names[s], height.tolist()))

    stems, agg = asof_aggregate(graph_height, logger)
    asof = asof_features(agg)
    stems_full, agg_full = degree_aggregate(logger)
    if stems_full != stems:
        raise ValueError("tip and as-of aggregates are not aligned")
    full = degree_features(agg_full)
    position = {s: i for i, s in enumerate(stems)}
    order = {s: np.array([position[a] for a in names[s]]) for s in data}

    age = {k: v for k, v in asof.items() if k.endswith("_mean_logage")}
    variants = (("base", None), ("degree", full), ("asof", asof), ("union", {**full, **asof}),
                ("degree_age", {**full, **age}))
    out = {"variants": {}}
    for name, extra in variants:
        x = {s: np.hstack([x_base[s], matrix(extra, order[s])[0]]) if extra else x_base[s] for s in data}
        est, (s_va, s_te) = fit_score(x["train"], y["train"], [x["valid"], x["test"]])
        out["variants"][name] = {"features": int(x["train"].shape[1]), **evaluate(est, y, raw, s_va, s_te),
                                 "time_matched": time_matched_metrics(y["test"], s_te, year_te)}
        np.save(f"data/models/v7/chain_union_scores_{name}.npy", s_te)
        logger.info("%s: %s", name, json.dumps(out["variants"][name]))
        json.dump(out, open(out_path, "w"), indent=2)
    logger.info("done")


if __name__ == "__main__":
    main()

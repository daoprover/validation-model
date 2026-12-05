"""Do the activity features (feature set v5) help on graphs that share no counterparty with training?

validate_degree_model.py (activity) found AP 0.859 -> 0.860 on the 7,963 test graphs without a shared
counterparty, against 0.832 -> 0.840 on the rest, from one seed. Here: seeds 42/43/44 for
    degree, +rate, +life, +recv, rlr (all three),
with AP and ROC AUC on the no-overlap subset, on the overlapping rest, and on the whole test set.
The per-graph count of shared counterparty rows is cached in data/models/v7/test_shared_with_train.npz.
Output: data/models/v7/no_overlap_chain_activity.json
"""
import json
import logging
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, ".")
sys.path.insert(0, "data/models/v7")
from ablation_counterparty import matrix
from evaluation.families import WHITE
from models.gnn.gat.hyperparams import GatHyperParams
from models.gnn.gat.train_gat import cached_dataset, graph_cache
from models.tabular.features import feature_table, to_matrix
from seeds_chain_shape import features, fit

SHARED = "data/models/v7/test_shared_with_train.npz"


def shared_counts(train_names, test_names, logger):
    if os.path.exists(SHARED):
        z = np.load(SHARED)
        by_name = dict(zip(z["names"].tolist(), z["shared"].tolist()))
        return np.array([by_name[n] for n in test_names])
    from validate_degree_model import shared_with_train
    shared = shared_with_train(train_names, test_names, logger)
    np.savez(SHARED, names=np.array(test_names), shared=shared)
    return shared


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("no-overlap")
    out_path = "data/models/v7/no_overlap_chain_activity.json"
    hp = GatHyperParams("models/tabular/hyperparams_v5_f3.json")
    encoder = LabelEncoder().fit(["anomaly", "white"])
    cache = graph_cache(hp, logger)
    data = {s: cached_dataset(hp, getattr(hp.dataset, s), encoder, logger, cache) for s in ("train", "test")}
    rows = {s: feature_table(d, logger=logger, feature_set="v3") for s, d in data.items()}
    x_base = {s: to_matrix(rows[s], False, "v3")[0] for s in data}
    y = {s: np.array([l != WHITE for l in data[s].raw_labels], dtype=int) for s in data}
    names = {s: [k[0] for k in data[s].keys] for s in data}

    stems, groups = features(logger)
    position = {s: i for i, s in enumerate(stems)}
    order = {s: np.array([position[a] for a in names[s]]) for s in data}
    none = shared_counts(names["train"], names["test"], logger) == 0
    subsets = {"no_overlap": none, "overlap": ~none, "all": np.ones(len(none), bool)}
    out = {"subsets": {k: {"graphs": int(m.sum()), "anomalies": int(y["test"][m].sum())} for k, m in subsets.items()},
           "variants": {}}
    degree = groups["degree"]
    variants = [("degree", degree)] + [(f"+{g}", {**degree, **groups[g]}) for g in ("rate", "life", "recv")]
    variants.append(("rlr", {**degree, **groups["rate"], **groups["life"], **groups["recv"]}))
    for name, feats in variants:
        x = {s: np.hstack([x_base[s], matrix(feats, order[s])[0]]) for s in data}
        runs = []
        for seed in (42, 43, 44):
            s_te = fit(x["train"], y["train"], x["test"], seed)
            runs.append({f"{metric}_{k}": float(fn(y["test"][m], s_te[m])) for k, m in subsets.items()
                         for metric, fn in (("ap", average_precision_score), ("auc", roc_auc_score))})
        out["variants"][name] = {"runs": runs, **{f"{k}_mean": float(np.mean([r[k] for r in runs])) for k in runs[0]},
                                 **{f"{k}_std": float(np.std([r[k] for r in runs], ddof=1)) for k in runs[0]}}
        logger.info("%s: %s", name, json.dumps({k: round(v, 4) for k, v in out["variants"][name].items() if k != "runs"}))
        json.dump(out, open(out_path, "w"), indent=2)
    logger.info("done")


if __name__ == "__main__":
    main()

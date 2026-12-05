"""Is the hub-feature gain real, or label leakage through the dataset's composition?

The v7 hub counts (graphs a counterparty appears in) were taken over every split_v4 graph. The
dataset over-represents anomaly campaigns, so a campaign's collector address appears in many
anomaly graphs; a high count could then mean "shares a counterparty with other anomalies" rather
than "talks to a service". Counting sets, each leave-one-out (a row's own graph never counts):
- all: every graph (the v7 ablation's setting);
- train: train graphs only (no valid/test graph contributes);
- train_white: train whites only (popularity among normal activity; no campaign enrichment);
- train_anomaly: train anomalies only (the sibling signal; diagnostic, not a candidate).
If train_white keeps most of the gain, the signal is service-ness and generalises.
Output: data/models/v7/hub_leak_check.json
"""
import json
import logging
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, ".")
sys.path.insert(0, "data/models/v7")
from ablation_counterparty import (CATEGORIES, HUB, _precision_at_recall, _ratio, chunk_paths, fit_score,
                                   matrix)
from evaluation.families import WHITE, category_of, family_report
from extract_counterparties import ROLES
from models.gnn.gat.hyperparams import GatHyperParams
from models.gnn.gat.threshold import choose_threshold
from models.gnn.gat.train_gat import cached_dataset, graph_cache
from models.tabular.features import feature_table, to_matrix


def hub_table(counted, logger, buckets=16):
    """Sorted unique hashes and graph counts, over graphs whose stem is in ``counted``."""
    per_chunk = []
    for path in chunk_paths():
        z = np.load(path)
        keep_graph = np.array([s in counted for s in z["stems"].tolist()])
        gidx = np.repeat(np.arange(len(keep_graph)), np.diff(z["offsets"]))
        rows = keep_graph[gidx]
        h, g = z["hash"][rows], gidx[rows]
        order = np.lexsort((g, h))
        h, g = h[order], g[order]
        new_pair = np.r_[True, (h[1:] != h[:-1]) | (g[1:] != g[:-1])] if len(h) else np.zeros(0, bool)
        unique, counts = np.unique(h[new_pair], return_counts=True)
        per_chunk.append((unique, counts.astype(np.uint32)))
    shift = np.uint64(64 - int(np.log2(buckets)))
    us, cs = [], []
    for b in range(buckets):
        lo = np.uint64(b) << shift
        parts_u, parts_c = [], []
        for unique, counts in per_chunk:
            i = np.searchsorted(unique, lo)
            j = len(unique) if b == buckets - 1 else np.searchsorted(unique, np.uint64(b + 1) << shift)
            parts_u.append(unique[i:j])
            parts_c.append(counts[i:j])
        u, inverse = np.unique(np.concatenate(parts_u), return_inverse=True)
        us.append(u)
        cs.append(np.bincount(inverse, weights=np.concatenate(parts_c)).astype(np.uint32))
    u, c = np.concatenate(us), np.concatenate(cs)
    logger.info("counted graphs %d: distinct %d, hubs %d", len(counted), len(u), int((c >= HUB).sum()))
    return u, c


def hub_aggregate(counted, hub_u, hub_c):
    """Per-graph hub sums with leave-one-out counts; returns (stems, aggregates)."""
    stems, parts = [], {}

    def put(name, values):
        parts.setdefault(name, []).append(values)

    for path in chunk_paths():
        z = np.load(path)
        n = len(z["stems"])
        stems.extend(z["stems"].tolist())
        own = np.array([s in counted for s in z["stems"].tolist()], dtype=np.int64)
        gidx = np.repeat(np.arange(n), np.diff(z["offsets"]))
        h, roles, amounts = z["hash"], z["role"], z["amount"]
        k = np.minimum(np.searchsorted(hub_u, h), max(len(hub_u) - 1, 0))
        count = np.where(hub_u[k] == h, hub_c[k].astype(np.int64), 0)
        # a counterparty seen twice in one graph (two roles) still counts that graph once
        count = np.maximum(count - own[gidx], 0)
        loghub = np.log1p(count.astype(float))
        is_hub = count >= HUB
        for r, role in enumerate(ROLES[:2]):
            m = roles == r
            g, a = gidx[m], amounts[m]
            put(f"{role}_count", np.bincount(g, minlength=n))
            put(f"{role}_value", np.bincount(g, weights=a, minlength=n))
            put(f"{role}_hub", np.bincount(g, weights=is_hub[m], minlength=n))
            put(f"{role}_hub_value", np.bincount(g, weights=a * is_hub[m], minlength=n))
            put(f"{role}_loghub_sum", np.bincount(g, weights=loghub[m], minlength=n))
        maxhub = np.zeros(n)
        np.maximum.at(maxhub, gidx, loghub)
        put("max_loghub", maxhub)
    return stems, {name: np.concatenate(v).astype(float) for name, v in parts.items()}


def hub_features(agg):
    feats = {}
    for role in ROLES[:2]:
        count = agg[f"{role}_count"]
        feats[f"cp_{role}_n"] = np.log1p(count)
        feats[f"cp_{role}_hub_frac"] = _ratio(agg[f"{role}_hub"], count)
        feats[f"cp_{role}_hub_value"] = _ratio(agg[f"{role}_hub_value"], agg[f"{role}_value"])
        feats[f"cp_{role}_mean_loghub"] = _ratio(agg[f"{role}_loghub_sum"], count)
    feats["cp_max_loghub"] = agg["max_loghub"]
    return feats


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("hub-check")
    out_path = "data/models/v7/hub_leak_check.json"
    hp = GatHyperParams("models/tabular/hyperparams_v5_f3.json")
    encoder = LabelEncoder().fit(["anomaly", "white"])
    cache = graph_cache(hp, logger)
    data = {s: cached_dataset(hp, getattr(hp.dataset, s), encoder, logger, cache) for s in ("train", "valid", "test")}
    rows = {s: feature_table(d, logger=logger, feature_set="v3") for s, d in data.items()}
    x_base = {s: to_matrix(rows[s], False, "v3")[0] for s in data}
    raw = {s: list(data[s].raw_labels) for s in data}
    y = {s: np.array([l != WHITE for l in raw[s]], dtype=int) for s in data}
    names = {s: [k[0] for k in data[s].keys] for s in data}
    every = set().union(*names.values())
    sets = {"all": every, "train": set(names["train"]),
            "train_white": {a for a, l in zip(names["train"], raw["train"]) if l == WHITE},
            "train_anomaly": {a for a, l in zip(names["train"], raw["train"]) if l != WHITE}}
    cat_te = np.array([category_of(l) if l != WHITE else WHITE for l in raw["test"]])
    out = {}
    for name, counted in sets.items():
        hub_u, hub_c = hub_table(counted, logger)
        stems, agg = hub_aggregate(counted, hub_u, hub_c)
        del hub_u, hub_c
        position = {s: i for i, s in enumerate(stems)}
        x = {}
        for s in data:
            order = np.array([position[a] for a in names[s]])
            x[s] = np.hstack([x_base[s], matrix(hub_features(agg), order)[0]])
        est, (s_va, s_te) = fit_score(x["train"], y["train"], [x["valid"], x["test"]])
        thr = choose_threshold(y["valid"], s_va, "f0.5")["chosen"]["threshold"]
        fam = family_report(raw["test"], s_te, thr, ("Cerber", "Locky"), 10)
        per_cat = {}
        for c in CATEGORIES:
            sub = (cat_te == c) | (y["test"] == 0)
            per_cat[c] = round(float(average_precision_score((cat_te[sub] == c).astype(int), s_te[sub])), 4)
        out[name] = {"counted_graphs": len(counted), "iterations": int(est.n_iter_),
                     "valid_ap": float(average_precision_score(y["valid"], s_va)),
                     "test_auc": float(roc_auc_score(y["test"], s_te)), "test_ap": fam["ap"],
                     "test_ap_without_dominant": fam["ap_without_dominant"], "test_macro_ap": fam["macro_ap"],
                     "precision_at_recall_0.9": float(_precision_at_recall(y["test"], s_te, 0.9)),
                     "test_ap_by_category": per_cat}
        logger.info("%s: %s", name, json.dumps(out[name]))
        json.dump(out, open(out_path, "w"), indent=2)
    logger.info("done")


if __name__ == "__main__":
    main()

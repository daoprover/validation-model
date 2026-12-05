"""More from the chain tables: rate, lifetime, receive share, degree shape (v7e).

Feature set v4 summarises a counterparty by its transaction count only (mean, max, service and
one-shot shares). The two chain passes hold more per counterparty:
- span (chain_span.py): first and last block -> lifetime and activity rate (transactions per block
  of lifetime; an exchange is busy whenever it is seen, an old dormant address is not);
- recv (chain_degree.py): transactions where it is an output -> receive share (1.0 = never spent).
And the v4 summary drops the shape of the degree distribution inside a graph (spread, minimum,
value-weighted mean, middle and very large tiers).
Variants on top of base + cd_* (tip degree), fixed v5 tabular params, with time-matched metrics:
    degree, +rate, +life, +recv, +shape, all.
Output: data/models/v7/ablation_chain_shape.json
"""
import json
import logging
import sys

import numpy as np
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, ".")
sys.path.insert(0, "data/models/v7")
from ablation_chain_degree import DEGREE_DIR, USED_ROLES, degree_aggregate, degree_features, evaluate
from ablation_counterparty import _ratio, chunk_paths, fit_score, matrix
from evaluation.families import WHITE
from evaluation.time_match import time_matched_metrics
from extract_counterparties import ROLES
from models.gnn.gat.hyperparams import GatHyperParams
from models.gnn.gat.train_gat import cached_dataset, graph_cache
from models.tabular.features import feature_table, to_matrix

SPAN_DIR = "/mnt/mydrive/validation-model/v7_chain_span"
MEGA = 100_000


def shape_aggregate(logger):
    targets = np.load(f"{DEGREE_DIR}/targets.npy", mmap_mode="r")
    saved = np.load(f"{DEGREE_DIR}/degree.npz")
    degree, recv = saved["tx"], saved["recv"]
    span = np.load(f"{SPAN_DIR}/span.npz")
    first, last = span["first"], span["last"]
    stems, parts = [], {}

    def put(name, values):
        parts.setdefault(name, []).append(values)

    for path in chunk_paths():
        z = np.load(path)
        n = len(z["stems"])
        stems.extend(z["stems"].tolist())
        gidx = np.repeat(np.arange(n), np.diff(z["offsets"]))
        h, roles, amounts = z["hash"], z["role"], z["amount"]
        k = np.searchsorted(targets, h)
        d = degree[k].astype(float)
        logd = np.log1p(d)
        life = last[k].astype(float) - first[k].astype(float) + 1.0
        loglife = np.log(life)
        lograte = np.log(d / life)
        share = recv[k] / np.maximum(d, 1.0)
        unspent = recv[k] == degree[k]
        middle, mega = (d >= 10) & (d < 1000), d >= MEGA
        for r in USED_ROLES:
            role = ROLES[r]
            m = roles == r
            g, a = gidx[m], amounts[m]
            put(f"{role}_count", np.bincount(g, minlength=n))
            put(f"{role}_value", np.bincount(g, weights=a, minlength=n))
            for name, values in (("lograte", lograte), ("loglife", loglife), ("share", share), ("unspent", unspent),
                                 ("middle", middle), ("mega", mega), ("logd", logd), ("logd_sq", logd ** 2)):
                put(f"{role}_{name}_sum", np.bincount(g, weights=values[m], minlength=n))
            put(f"{role}_logd_value", np.bincount(g, weights=a * logd[m], minlength=n))
            for name, values, start, op in (("lograte_max", lograte, -np.inf, np.maximum),
                                            ("logd_min", logd, np.inf, np.minimum)):
                extreme = np.full(n, start)
                op.at(extreme, g, values[m])
                put(f"{role}_{name}", extreme)
        logger.info("aggregate %s: %d graphs, %d rows", path.rsplit("/", 1)[1], n, len(h))
    return stems, {name: np.concatenate(v).astype(float) for name, v in parts.items()}


def shape_features(agg):
    groups = {"rate": {}, "life": {}, "recv": {}, "shape": {}}
    for r in USED_ROLES:
        role = ROLES[r]
        count = agg[f"{role}_count"]
        some = count > 0
        groups["rate"][f"cs_{role}_mean_lograte"] = _ratio(agg[f"{role}_lograte_sum"], count)
        groups["rate"][f"cs_{role}_max_lograte"] = np.where(some, agg[f"{role}_lograte_max"], np.nan)
        groups["life"][f"cs_{role}_mean_loglife"] = _ratio(agg[f"{role}_loglife_sum"], count)
        groups["recv"][f"cs_{role}_recv_share"] = _ratio(agg[f"{role}_share_sum"], count)
        groups["recv"][f"cs_{role}_unspent_frac"] = _ratio(agg[f"{role}_unspent_sum"], count)
        mean = _ratio(agg[f"{role}_logd_sum"], count)
        groups["shape"][f"cs_{role}_std_logd"] = np.sqrt(np.maximum(_ratio(agg[f"{role}_logd_sq_sum"], count) - mean ** 2, 0.0))
        groups["shape"][f"cs_{role}_min_logd"] = np.where(some, agg[f"{role}_logd_min"], np.nan)
        groups["shape"][f"cs_{role}_value_logd"] = _ratio(agg[f"{role}_logd_value"], agg[f"{role}_value"])
        groups["shape"][f"cs_{role}_middle_frac"] = _ratio(agg[f"{role}_middle_sum"], count)
        groups["shape"][f"cs_{role}_mega_frac"] = _ratio(agg[f"{role}_mega_sum"], count)
    return groups


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("chain-shape")
    out_path = "data/models/v7/ablation_chain_shape.json"
    hp = GatHyperParams("models/tabular/hyperparams_v5_f3.json")
    encoder = LabelEncoder().fit(["anomaly", "white"])
    cache = graph_cache(hp, logger)
    data = {s: cached_dataset(hp, getattr(hp.dataset, s), encoder, logger, cache) for s in ("train", "valid", "test")}
    rows = {s: feature_table(d, logger=logger, feature_set="v3") for s, d in data.items()}
    x_base = {s: to_matrix(rows[s], False, "v3")[0] for s in data}
    timed = to_matrix(rows["test"], True, "v3")
    year_te = timed[0][:, timed[1].index("year_med")]
    raw = {s: list(data[s].raw_labels) for s in data}
    y = {s: np.array([l != WHITE for l in raw[s]], dtype=int) for s in data}
    names = {s: [k[0] for k in data[s].keys] for s in data}

    stems, agg = shape_aggregate(logger)
    groups = shape_features(agg)
    stems_full, agg_full = degree_aggregate(logger)
    if stems_full != stems:
        raise ValueError("aggregates are not aligned")
    full = degree_features(agg_full)
    position = {s: i for i, s in enumerate(stems)}
    order = {s: np.array([position[a] for a in names[s]]) for s in data}

    everything = {k: v for g in groups.values() for k, v in g.items()}
    variants = [("degree", {})] + [(f"+{name}", g) for name, g in groups.items()] + [("all", everything)]
    out = {"variants": {}}
    for name, extra in variants:
        feats = {**full, **extra}
        x = {s: np.hstack([x_base[s], matrix(feats, order[s])[0]]) for s in data}
        est, (s_va, s_te) = fit_score(x["train"], y["train"], [x["valid"], x["test"]])
        out["variants"][name] = {"features": int(x["train"].shape[1]), **evaluate(est, y, raw, s_va, s_te),
                                 "time_matched": time_matched_metrics(y["test"], s_te, year_te)}
        logger.info("%s: %s", name, json.dumps(out["variants"][name]))
        json.dump(out, open(out_path, "w"), indent=2)
    logger.info("done")


if __name__ == "__main__":
    main()

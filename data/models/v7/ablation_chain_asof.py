"""Chain degree as of the graph's own time (v7c): does the degree gain survive without future activity?

chain_degree.py counts each counterparty's transactions up to block 975359. For a graph whose last
transaction is at height h, the as-of degree is approximated from the counterparty's first and last
block (chain_span.py), assuming uniform activity over its lifetime:
    asof = tx * clip((h - first + 1) / (last - first + 1), 0, 1)
Age at the graph's time (h - first) uses past information only.
The same per-role summaries as ablation_chain_degree are built from the as-of degree, plus mean log age.

Variants: base, degree (to the chain tip, reference), asof; then with absolute time features as a
control (base_time, asof_time), and AP within the 2013-2018 white era.
Output: data/models/v7/ablation_chain_asof.json
"""
import json
import logging
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, ".")
sys.path.insert(0, "data/models/v7")
from ablation_chain_degree import DEGREE_DIR, ONE_SHOT, SERVICE, USED_ROLES, degree_features, evaluate
from ablation_counterparty import _ratio, chunk_paths, fit_score, matrix
from evaluation.families import WHITE
from extract_counterparties import ROLES
from models.gnn.gat.hyperparams import GatHyperParams
from models.gnn.gat.train_gat import cached_dataset, graph_cache
from models.tabular.features import feature_table, to_matrix

SPAN_DIR = "/mnt/mydrive/validation-model/v7_chain_span"
REST = "http://127.0.0.1:8332/rest"
END = 975359
ERA = (2013.0, 2019.0)


def block_times(logger):
    """Unix time of every block 0..END from REST headers (cached)."""
    path = f"{SPAN_DIR}/block_times.npy"
    if os.path.exists(path):
        return np.load(path)
    times = []
    height = 0
    while height <= END:
        with urllib.request.urlopen(f"{REST}/blockhashbyheight/{height}.json", timeout=60) as r:
            block_hash = json.loads(r.read())["blockhash"]
        with urllib.request.urlopen(f"{REST}/headers/{block_hash}.bin?count=2000", timeout=60) as r:
            raw = r.read()
        for i in range(len(raw) // 80):
            times.append(int.from_bytes(raw[i * 80 + 68:i * 80 + 72], "little"))
        height += len(raw) // 80
    times = np.array(times[:END + 1], dtype=np.int64)
    np.save(path, times)
    logger.info("block times: %d blocks", len(times))
    return times


def year_to_unix(year):
    """Inverse of models.tabular.features._year (year + yday/366), to day precision."""
    whole = np.floor(year)
    out = np.full(len(year), np.nan)
    for i, (y, f) in enumerate(zip(whole, year - whole)):
        if np.isnan(y):
            continue
        moment = datetime(int(y), 1, 1, tzinfo=timezone.utc) + timedelta(days=f * 366 - 1)
        out[i] = moment.timestamp()
    return out


def asof_aggregate(graph_height, logger):
    """Per-graph summaries of as-of degree and age; ``graph_height`` maps stem -> height (NaN unknown)."""
    targets = np.load(f"{DEGREE_DIR}/targets.npy", mmap_mode="r")
    degree = np.load(f"{DEGREE_DIR}/degree.npz")["tx"]
    span = np.load(f"{SPAN_DIR}/span.npz")
    first, last = span["first"], span["last"]
    stems, parts = [], {}

    def put(name, values):
        parts.setdefault(name, []).append(values)

    for path in chunk_paths():
        z = np.load(path)
        n = len(z["stems"])
        chunk_stems = z["stems"].tolist()
        stems.extend(chunk_stems)
        h_graph = np.array([graph_height.get(s, np.nan) for s in chunk_stems])
        gidx = np.repeat(np.arange(n), np.diff(z["offsets"]))
        h, roles, amounts = z["hash"], z["role"], z["amount"]
        k = np.searchsorted(targets, h)
        f, l, d = first[k].astype(float), last[k].astype(float), degree[k].astype(float)
        hg = h_graph[gidx]
        hg = np.where(np.isnan(hg), END, hg)  # unknown time: no correction
        share = np.clip((hg - f + 1) / (l - f + 1), 0.0, 1.0)
        asof = np.maximum(d * share, 1.0)  # the counterparty transacted with the target at least once
        logd = np.log1p(asof)
        logage = np.log1p(np.maximum(hg - f, 0.0))
        service, one_shot = asof >= SERVICE, asof <= ONE_SHOT
        for r in USED_ROLES:
            role = ROLES[r]
            m = roles == r
            g, a = gidx[m], amounts[m]
            put(f"{role}_count", np.bincount(g, minlength=n))
            put(f"{role}_value", np.bincount(g, weights=a, minlength=n))
            put(f"{role}_logd_sum", np.bincount(g, weights=logd[m], minlength=n))
            put(f"{role}_service", np.bincount(g, weights=service[m], minlength=n))
            put(f"{role}_service_value", np.bincount(g, weights=a * service[m], minlength=n))
            put(f"{role}_one_shot", np.bincount(g, weights=one_shot[m], minlength=n))
            put(f"{role}_logage_sum", np.bincount(g, weights=logage[m], minlength=n))
            mx = np.zeros(n)
            np.maximum.at(mx, g, logd[m])
            put(f"{role}_logd_max", mx)
        logger.info("aggregate %s: %d graphs, %d rows, %.3f mean share", path.rsplit("/", 1)[1], n, len(h),
                    float(share.mean()))
    return stems, {name: np.concatenate(v).astype(float) for name, v in parts.items()}


def asof_features(agg):
    feats = {k.replace("cd_", "ca_"): v for k, v in degree_features(agg).items()}
    for r in USED_ROLES:
        role = ROLES[r]
        feats[f"ca_{role}_mean_logage"] = _ratio(agg[f"{role}_logage_sum"], agg[f"{role}_count"])
    return feats


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("chain-asof")
    out_path = "data/models/v7/ablation_chain_asof.json"
    hp = GatHyperParams("models/tabular/hyperparams_v5_f3.json")
    encoder = LabelEncoder().fit(["anomaly", "white"])
    cache = graph_cache(hp, logger)
    data = {s: cached_dataset(hp, getattr(hp.dataset, s), encoder, logger, cache) for s in ("train", "valid", "test")}
    rows = {s: feature_table(d, logger=logger, feature_set="v3") for s, d in data.items()}
    x_base = {s: to_matrix(rows[s], False, "v3")[0] for s in data}
    timed = {s: to_matrix(rows[s], True, "v3") for s in data}
    x_time = {s: timed[s][0] for s in data}
    raw = {s: list(data[s].raw_labels) for s in data}
    y = {s: np.array([l != WHITE for l in raw[s]], dtype=int) for s in data}
    names = {s: [k[0] for k in data[s].keys] for s in data}

    times = np.maximum.accumulate(block_times(logger))  # header times are not strictly increasing
    graph_height = {}
    for s in data:
        cols = timed[s][1]
        unix = year_to_unix(x_time[s][:, cols.index("year_last")])
        height = np.searchsorted(times, unix, side="right") - 1.0
        height[np.isnan(unix)] = np.nan
        graph_height.update(zip(names[s], height.tolist()))
    logger.info("graph heights: %d known of %d", sum(not np.isnan(v) for v in graph_height.values()), len(graph_height))

    stems, agg = asof_aggregate(graph_height, logger)
    position = {s: i for i, s in enumerate(stems)}
    order = {s: np.array([position[a] for a in names[s]]) for s in data}
    asof = asof_features(agg)
    from ablation_chain_degree import degree_aggregate
    full = degree_features(degree_aggregate(logger)[1])

    year_te = x_time["test"][:, timed["test"][1].index("year_med")]
    in_era = (year_te >= ERA[0]) & (year_te < ERA[1])
    out = {"era": ERA, "test_in_era": int(in_era.sum()), "variants": {}, "in_era": {}}
    for k in ("ca_sender_mean_logd", "ca_receiver_mean_logd"):
        v = asof[k][order["test"]]
        ok = ~np.isnan(v) & ~np.isnan(year_te) & (y["test"] == 0)
        out.setdefault("white_corr_with_year", {})[k] = round(float(np.corrcoef(v[ok], year_te[ok])[0, 1]), 3)
    logger.info("white corr with year: %s", out["white_corr_with_year"])
    variants = (("base", x_base, None), ("degree", x_base, full), ("asof", x_base, asof),
                ("base_time", x_time, None), ("asof_time", x_time, asof))
    for name, x0, extra in variants:
        x = {s: np.hstack([x0[s], matrix(extra, order[s])[0]]) if extra else x0[s] for s in data}
        est, (s_va, s_te) = fit_score(x["train"], y["train"], [x["valid"], x["test"]])
        out["variants"][name] = {"features": int(x["train"].shape[1]), **evaluate(est, y, raw, s_va, s_te)}
        out["in_era"][name] = {"ap": float(average_precision_score(y["test"][in_era], s_te[in_era])),
                               "auc": float(roc_auc_score(y["test"][in_era], s_te[in_era]))}
        logger.info("%s: %s | in era %s", name, json.dumps(out["variants"][name]), out["in_era"][name])
        json.dump(out, open(out_path, "w"), indent=2)
    logger.info("done")


if __name__ == "__main__":
    main()

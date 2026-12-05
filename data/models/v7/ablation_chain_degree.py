"""Does chain-wide counterparty degree help the tabular model? (v7b; honest replacement for dataset hub counts)

Degree = transactions a counterparty appears in on the whole chain up to block 975359
(chain_degree.py), so it does not depend on which graphs the dataset sampled. Per graph, for
senders, receivers and co-outputs: log count, mean/max log degree, share of counterparties that look
like services (degree >= 1000) or one-shot addresses (degree <= 2), and the value-weighted service share.

Variants: base (v3 features) and degree (v3 + degree). Same fixed v5 tabular params, F0.5 threshold
on validation. Output: data/models/v7/ablation_chain_degree.json
"""
import json
import logging
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, ".")
sys.path.insert(0, "data/models/v7")
from ablation_counterparty import CATEGORIES, _precision_at_recall, _ratio, chunk_paths, fit_score, matrix
from evaluation.families import WHITE, category_of, family_report
from extract_counterparties import ROLES
from models.gnn.gat.hyperparams import GatHyperParams
from models.gnn.gat.threshold import choose_threshold
from models.gnn.gat.train_gat import cached_dataset, graph_cache
from models.tabular.features import feature_table, to_matrix

DEGREE_DIR = "/mnt/mydrive/validation-model/v7_chain_degree"
SERVICE, ONE_SHOT = 1000, 2
USED_ROLES = (0, 1, 3)  # sender, receiver, co_output


def degree_aggregate(logger):
    targets = np.load(f"{DEGREE_DIR}/targets.npy", mmap_mode="r")
    degree = np.load(f"{DEGREE_DIR}/degree.npz")["tx"]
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
        if not (targets[k] == h).all():
            raise ValueError(f"{path}: counterparties missing from the degree table")
        d = degree[k].astype(float)
        logd = np.log1p(d)
        service, one_shot = d >= SERVICE, d <= ONE_SHOT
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
            mx = np.zeros(n)
            np.maximum.at(mx, g, logd[m])
            put(f"{role}_logd_max", mx)
        logger.info("aggregate %s: %d graphs, %d rows", path.rsplit("/", 1)[1], n, len(h))
    return stems, {name: np.concatenate(v).astype(float) for name, v in parts.items()}


def degree_features(agg):
    feats = {}
    for r in USED_ROLES:
        role = ROLES[r]
        count = agg[f"{role}_count"]
        feats[f"cd_{role}_n"] = np.log1p(count)
        feats[f"cd_{role}_mean_logd"] = _ratio(agg[f"{role}_logd_sum"], count)
        feats[f"cd_{role}_max_logd"] = np.where(count > 0, agg[f"{role}_logd_max"], np.nan)
        feats[f"cd_{role}_service_frac"] = _ratio(agg[f"{role}_service"], count)
        feats[f"cd_{role}_service_value"] = _ratio(agg[f"{role}_service_value"], agg[f"{role}_value"])
        feats[f"cd_{role}_one_shot_frac"] = _ratio(agg[f"{role}_one_shot"], count)
    return feats


def evaluate(est, y, raw, s_va, s_te):
    thr = choose_threshold(y["valid"], s_va, "f0.5")["chosen"]["threshold"]
    fam = family_report(raw["test"], s_te, thr, ("Cerber", "Locky"), 10)
    cat_te = np.array([category_of(l) if l != WHITE else WHITE for l in raw["test"]])
    flagged = s_te >= thr
    per_cat = {}
    for c in CATEGORIES:
        sub = (cat_te == c) | (y["test"] == 0)
        if (cat_te == c).sum():
            per_cat[c] = round(float(average_precision_score((cat_te[sub] == c).astype(int), s_te[sub])), 4)
    return {"iterations": int(est.n_iter_), "valid_ap": float(average_precision_score(y["valid"], s_va)),
            "test_auc": float(roc_auc_score(y["test"], s_te)), "test_ap": fam["ap"],
            "test_ap_without_dominant": fam["ap_without_dominant"], "test_macro_ap": fam["macro_ap"],
            "precision": float(y["test"][flagged].mean()) if flagged.any() else float("nan"),
            "recall": float(flagged[y["test"] == 1].mean()), "false_alarm_rate": fam["false_alarm_rate"],
            "precision_at_recall_0.9": float(_precision_at_recall(y["test"], s_te, 0.9)),
            "test_ap_by_category": per_cat}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("chain-degree")
    out_path = "data/models/v7/ablation_chain_degree.json"
    hp = GatHyperParams("models/tabular/hyperparams_v5_f3.json")
    encoder = LabelEncoder().fit(["anomaly", "white"])
    cache = graph_cache(hp, logger)
    data = {s: cached_dataset(hp, getattr(hp.dataset, s), encoder, logger, cache) for s in ("train", "valid", "test")}
    rows = {s: feature_table(d, logger=logger, feature_set="v3") for s, d in data.items()}
    x_base = {s: to_matrix(rows[s], False, "v3")[0] for s in data}
    raw = {s: list(data[s].raw_labels) for s in data}
    y = {s: np.array([l != WHITE for l in raw[s]], dtype=int) for s in data}

    stems, agg = degree_aggregate(logger)
    position = {s: i for i, s in enumerate(stems)}
    order = {s: np.array([position[k[0]] for k in data[s].keys]) for s in data}
    feats = degree_features(agg)
    names = matrix(feats, order["train"])[1]
    out = {"service_degree": SERVICE, "one_shot_degree": ONE_SHOT, "features": names, "feature_means": {},
           "variants": {}}
    for s in ("train", "test"):
        cats = np.array([category_of(l) if l != WHITE else WHITE for l in raw[s]])
        out["feature_means"][s] = {c: {k: round(float(np.nanmean(feats[k][order[s]][cats == c])), 3)
                                       for k in ("cd_sender_mean_logd", "cd_receiver_mean_logd",
                                                 "cd_sender_service_frac")}
                                   for c in [WHITE] + CATEGORIES if (cats == c).sum()}
    logger.info("feature means: %s", json.dumps(out["feature_means"], indent=1))
    for name, extra in (("base", None), ("degree", feats)):
        x = {s: np.hstack([x_base[s], matrix(extra, order[s])[0]]) if extra else x_base[s] for s in data}
        est, (s_va, s_te) = fit_score(x["train"], y["train"], [x["valid"], x["test"]])
        out["variants"][name] = {"features": int(x["train"].shape[1]), **evaluate(est, y, raw, s_va, s_te)}
        logger.info("%s: %s", name, json.dumps(out["variants"][name]))
        np.save(f"data/models/v7/chain_degree_scores_{name}.npy", np.stack([s_te]))
        json.dump(out, open(out_path, "w"), indent=2)
    logger.info("done")


if __name__ == "__main__":
    main()

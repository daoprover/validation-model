"""Do counterparty features help? Tabular ablation with the fixed best v5 setting (features v3, split_v4).

Counterparties come from extract_counterparties.py (hashed, per role). Two feature groups:
- exposure: links to KNOWN anomaly addresses E. E = every labelled anomaly address we have
  (BitcoinHeist, top-up target lists without co-spend labels, external label tables) MINUS every
  graph target of split_v4 (train, valid, test, excluded). No row can see its own label or the label
  of any evaluated graph, and train and test rows see E the same way.
- hub (label-free): how many split_v4 graphs each counterparty appears in, as a proxy for services
  and exchanges; counted over all splits (transductive, but uses no labels).

Variants: base, +exposure, +hub, +both; test metrics as in the v6/v7 ablations. Family hold-out: for
the larger weak families, drop the family from train AND from E (a new campaign has no known
addresses), then compare that family's test AP against the whites, base vs +both.
Output: data/models/v7/ablation_counterparty.json
"""
import csv
import glob
import json
import logging
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, ".")
sys.path.insert(0, "data/models/v7")
from evaluation.families import WHITE, category_of, family_of, family_report
from extract_counterparties import ROLES, address_hash
from models.gnn.gat.hyperparams import GatHyperParams
from models.gnn.gat.threshold import choose_threshold
from models.gnn.gat.train_gat import cached_dataset, graph_cache
from models.tabular.features import feature_table, to_matrix

PARAMS = {"learning_rate": 0.05, "max_leaf_nodes": 63, "l2_regularization": 3.0, "min_samples_leaf": 100,
          "max_features": 0.5}
CP_DIR = "/mnt/mydrive/validation-model/v7_counterparties"
SPLIT = "/mnt/mydrive/validation-model/v2/split_v4"
CATEGORIES = ["ransomware", "scam", "extortion", "illicit_service", "ransomware_reported", "theft", "sanctions",
              "terrorism"]
EXPOSURE_GROUPS = {"ransomware": ("ransomware", "ransomware_reported"), "scam": ("scam", "extortion"),
                   "other": ("illicit_service", "theft", "sanctions", "terrorism")}
GROUP_CODES = {g: i + 1 for i, g in enumerate(EXPOSURE_GROUPS)}
HUB = 50  # a counterparty seen in at least this many graphs counts as a hub


def known_anomalies(logger):
    """``{address: raw label}`` of every labelled anomaly address outside split_v4."""
    labels = {}
    with open("data/BitcoinHeistData.csv") as handle:
        for row in csv.reader(handle):
            if row and row[-1] != WHITE and row[-1] != "label":
                labels.setdefault(row[0], row[-1])
    cospend = {r["address"] for r in json.load(open("data/external/cospend_labels_v6.json"))["labels"]}
    for path in sorted(glob.glob("data/assets/v2/scan_topup*/targets.json")):
        for _, address, label in json.load(open(path))["targets"]:
            if label != WHITE and address not in cospend:
                labels.setdefault(address, label)
    for path in ("data/external/extra_labels_v2.json", "data/external/extra_labels_v3.json"):
        for row in json.load(open(path))["labels"]:
            labels.setdefault(row["address"], row["label"])
    in_split = set()
    for name in ("train", "valid", "test", "excluded"):
        in_split |= {p.rsplit("/", 1)[1][:-5] for p in glob.glob(f"{SPLIT}/{name}/*.gexf")}
    known = {a: l for a, l in labels.items() if a not in in_split}
    logger.info("labelled anomalies %d, outside split_v4 (E) %d", len(labels), len(known))
    return known


def chunk_paths():
    return [p for p in sorted(glob.glob(f"{CP_DIR}/*.npz")) if ".tmp." not in p]


def hub_table(logger, buckets=16):
    """Sorted unique counterparty hashes and the number of graphs each appears in (exact, streamed)."""
    per_chunk = []
    for path in chunk_paths():
        z = np.load(path)
        gidx = np.repeat(np.arange(len(z["stems"]), dtype=np.int64), np.diff(z["offsets"]))
        h = z["hash"]
        order = np.lexsort((gidx, h))
        h, g = h[order], gidx[order]
        new_pair = np.r_[True, (h[1:] != h[:-1]) | (g[1:] != g[:-1])]
        unique, counts = np.unique(h[new_pair], return_counts=True)
        per_chunk.append((unique, counts.astype(np.uint32)))
        logger.info("hub pass: %s, %d distinct", path.rsplit("/", 1)[1], len(unique))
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
    del per_chunk
    table = np.concatenate(us), np.concatenate(cs)
    logger.info("distinct counterparties %d, hubs (>= %d graphs) %d", len(table[0]), HUB, int((table[1] >= HUB).sum()))
    return table


def aggregate(logger, hub_u, hub_c, known_sorted, known_group, known_family, holdout_codes):
    """Per-graph sums over counterparty rows, streamed chunk by chunk. Returns (stems, {name: array})."""
    stems, parts = [], {}

    def put(name, values):
        parts.setdefault(name, []).append(values)

    for path in chunk_paths():
        z = np.load(path)
        offsets = z["offsets"]
        n = len(z["stems"])
        stems.extend(z["stems"].tolist())
        gidx = np.repeat(np.arange(n), np.diff(offsets))
        h, roles, amounts = z["hash"], z["role"], z["amount"]
        loghub = np.log1p(hub_c[np.searchsorted(hub_u, h)].astype(float))
        is_hub = loghub >= np.log1p(HUB)
        k = np.searchsorted(known_sorted, h)
        k = np.minimum(k, len(known_sorted) - 1)
        in_known = known_sorted[k] == h
        group = np.where(in_known, known_group[k], 0)
        family = np.where(in_known, known_family[k], -1)
        for r, role in enumerate(ROLES):
            m = roles == r
            g, a = gidx[m], amounts[m]
            put(f"{role}_count", np.bincount(g, minlength=n))
            put(f"{role}_value", np.bincount(g, weights=a, minlength=n))
            put(f"{role}_known", np.bincount(g, weights=in_known[m], minlength=n))
            put(f"{role}_known_value", np.bincount(g, weights=a * in_known[m], minlength=n))
            put(f"{role}_hub", np.bincount(g, weights=is_hub[m], minlength=n))
            put(f"{role}_hub_value", np.bincount(g, weights=a * is_hub[m], minlength=n))
            put(f"{role}_loghub_sum", np.bincount(g, weights=loghub[m], minlength=n))
            for code in holdout_codes:
                fm = family[m] == code
                put(f"{role}_known_f{code}", np.bincount(g, weights=fm, minlength=n))
                put(f"{role}_known_value_f{code}", np.bincount(g, weights=a * fm, minlength=n))
        for gname, gcode in GROUP_CODES.items():
            put(f"group_{gname}", np.bincount(gidx, weights=group == gcode, minlength=n))
            for code in holdout_codes:
                put(f"group_{gname}_f{code}", np.bincount(gidx, weights=(group == gcode) & (family == code), minlength=n))
        maxhub = np.zeros(n)
        np.maximum.at(maxhub, gidx, loghub)
        put("max_loghub", maxhub)
        logger.info("aggregate: %s (%d graphs, %d rows, %d known)", path.rsplit("/", 1)[1], n, len(h), int(in_known.sum()))
    return stems, {name: np.concatenate(values).astype(float) for name, values in parts.items()}


def _ratio(num, den):
    return np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)


def exposure_features(agg, family_code=None):
    """Known-anomaly exposure; with ``family_code`` that family's known addresses are left out of E."""
    def minus(name):
        return agg[name] - (agg[f"{name}_f{family_code}"] if family_code is not None else 0.0)

    feats, total = {}, 0.0
    for role in ROLES:
        known = minus(f"{role}_known")
        total = total + known
        feats[f"cp_{role}_known_n"] = np.log1p(known)
        feats[f"cp_{role}_known_frac"] = _ratio(known, agg[f"{role}_count"])
        feats[f"cp_{role}_known_value"] = _ratio(minus(f"{role}_known_value"), agg[f"{role}_value"])
    feats["cp_known_any"] = (total > 0).astype(float)
    for group in GROUP_CODES:
        feats[f"cp_known_{group}"] = np.log1p(minus(f"group_{group}"))
    return feats


def hub_features(agg):
    feats = {}
    for role in ROLES[:2]:  # senders and receivers
        count = agg[f"{role}_count"]
        feats[f"cp_{role}_n"] = np.log1p(count)
        feats[f"cp_{role}_hub_frac"] = _ratio(agg[f"{role}_hub"], count)
        feats[f"cp_{role}_hub_value"] = _ratio(agg[f"{role}_hub_value"], agg[f"{role}_value"])
        feats[f"cp_{role}_mean_loghub"] = _ratio(agg[f"{role}_loghub_sum"], count)
    feats["cp_max_loghub"] = agg["max_loghub"]
    return feats


def matrix(feats, order):
    names = sorted(feats)
    return np.stack([feats[k][order] for k in names], axis=1), names


def fit_score(x, y, x_eval, weights=None):
    w = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (1 - y).sum()))
    est = HistGradientBoostingClassifier(max_iter=2000, early_stopping=True, validation_fraction=0.1,
                                         n_iter_no_change=50, random_state=42, **PARAMS)
    est.fit(x, y, sample_weight=w)
    return est, [est.predict_proba(e)[:, 1] for e in x_eval]


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("counterparty")
    out_path = "data/models/v7/ablation_counterparty.json"
    hp = GatHyperParams("models/tabular/hyperparams_v5_f3.json")
    encoder = LabelEncoder().fit(["anomaly", "white"])
    cache = graph_cache(hp, logger)
    data = {s: cached_dataset(hp, getattr(hp.dataset, s), encoder, logger, cache) for s in ("train", "valid", "test")}
    rows = {s: feature_table(d, logger=logger, feature_set="v3") for s, d in data.items()}
    x_base = {s: to_matrix(rows[s], False, "v3")[0] for s in data}
    raw = {s: list(data[s].raw_labels) for s in data}
    y = {s: np.array([l != WHITE for l in raw[s]], dtype=int) for s in data}

    fam_tr = np.array([family_of(l) for l in raw["train"]])
    fam_te = np.array([family_of(l) for l in raw["test"]])
    test_counts = {f: int((fam_te == f).sum()) for f in set(fam_te) if f != WHITE}
    holdout = [f for f, c in sorted(test_counts.items(), key=lambda kv: -kv[1])
               if f not in ("Cerber", "Locky") and c >= 100][:6]

    known = known_anomalies(logger)
    known_hash = {address_hash(a): l for a, l in known.items()}
    known_sorted = np.array(sorted(known_hash), dtype=np.uint64)
    labels_sorted = [known_hash[h] for h in known_sorted.tolist()]
    group_by_category = {c: GROUP_CODES[g] for g, cs in EXPOSURE_GROUPS.items() for c in cs}
    known_group = np.array([group_by_category.get(category_of(l), GROUP_CODES["other"]) for l in labels_sorted],
                           dtype=np.int8)
    family_codes = {f: i for i, f in enumerate(sorted({family_of(l) for l in labels_sorted}))}
    known_family = np.array([family_codes[family_of(l)] for l in labels_sorted], dtype=np.int32)
    holdout_codes = [family_codes[f] for f in holdout if f in family_codes]
    hub_u, hub_c = hub_table(logger)
    stems, agg = aggregate(logger, hub_u, hub_c, known_sorted, known_group, known_family, holdout_codes)
    del hub_u, hub_c
    n = len(stems)
    position = {s: i for i, s in enumerate(stems)}
    order = {s: np.array([position.get(k[0], -1) for k in data[s].keys]) for s in data}
    for s in data:
        missing = int((order[s] < 0).sum())
        if missing:
            raise ValueError(f"{missing} {s} graphs have no counterparty rows")
    expo = exposure_features(agg)
    hubf = hub_features(agg)

    out = {"known_outside_split": len(known), "graphs": n, "holdout": {}, "exposure_rate": {}}
    any_known = expo["cp_known_any"]
    for s in data:
        cats = np.array([category_of(l) if l != WHITE else WHITE for l in raw[s]])
        out["exposure_rate"][s] = {c: round(float(any_known[order[s]][cats == c].mean()), 4)
                                   for c in [WHITE] + CATEGORIES if (cats == c).sum()}
    logger.info("exposure rate (share of graphs with a known-anomaly counterparty): %s",
                json.dumps(out["exposure_rate"], indent=1))

    groups = {"base": {}, "exposure": expo, "hub": hubf, "both": {**expo, **hubf}}
    cat_te = np.array([category_of(l) if l != WHITE else WHITE for l in raw["test"]])
    out["variants"] = {}
    for name, feats in groups.items():
        x = {}
        for s in data:
            extra = matrix(feats, order[s])[0] if feats else np.zeros((len(y[s]), 0))
            x[s] = np.hstack([x_base[s], extra])
        est, (s_va, s_te) = fit_score(x["train"], y["train"], [x["valid"], x["test"]])
        thr = choose_threshold(y["valid"], s_va, "f0.5")["chosen"]["threshold"]
        fam = family_report(raw["test"], s_te, thr, ("Cerber", "Locky"), 10)
        flagged = s_te >= thr
        per_cat = {}
        for c in CATEGORIES:
            sub = (cat_te == c) | (y["test"] == 0)
            if (cat_te == c).sum():
                per_cat[c] = round(float(average_precision_score((cat_te[sub] == c).astype(int), s_te[sub])), 4)
        out["variants"][name] = {
            "features": int(x["train"].shape[1]), "iterations": int(est.n_iter_),
            "valid_ap": float(average_precision_score(y["valid"], s_va)),
            "test_auc": float(roc_auc_score(y["test"], s_te)), "test_ap": fam["ap"],
            "test_ap_without_dominant": fam["ap_without_dominant"], "test_macro_ap": fam["macro_ap"],
            "precision": float(y["test"][flagged].mean()) if flagged.any() else float("nan"),
            "recall": float(flagged[y["test"] == 1].mean()), "false_alarm_rate": fam["false_alarm_rate"],
            "precision_at_recall_0.9": float(_precision_at_recall(y["test"], s_te, 0.9)),
            "test_ap_by_category": per_cat}
        logger.info("%s: %s", name, json.dumps(out["variants"][name]))
        json.dump(out, open(out_path, "w"), indent=2)

    # Family hold-out: the family leaves train and E.
    out["holdout"] = {}
    for family in holdout:
        keep = fam_tr != family
        code = family_codes.get(family)
        expo_f = exposure_features(agg, code) if code is not None else expo
        result = {"test_n": test_counts[family], "train_n_removed": int((~keep).sum()),
                  "known_removed": int((known_family == code).sum()) if code is not None else 0}
        for name, feats in (("base", {}), ("both", {**expo_f, **hubf})):
            x_tr = np.hstack([x_base["train"], matrix(feats, order["train"])[0]]) if feats else x_base["train"]
            x_te = np.hstack([x_base["test"], matrix(feats, order["test"])[0]]) if feats else x_base["test"]
            _, (s_te,) = fit_score(x_tr[keep], y["train"][keep], [x_te])
            sub = (fam_te == family) | (y["test"] == 0)
            result[f"{name}_ap_vs_white"] = round(float(average_precision_score((fam_te[sub] == family).astype(int),
                                                                                s_te[sub])), 4)
        out["holdout"][family] = result
        logger.info("holdout %s: %s", family, json.dumps(result))
        json.dump(out, open(out_path, "w"), indent=2)
    logger.info("done")


def _precision_at_recall(y, scores, level):
    from sklearn.metrics import precision_recall_curve

    precision, recall, _ = precision_recall_curve(y, scores)
    return precision[recall >= level].max()


if __name__ == "__main__":
    main()

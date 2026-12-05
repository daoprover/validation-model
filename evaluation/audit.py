"""Leakage and sanity audit of a train/validation/test split.

Hard checks (a split is unsafe if either fails):

* ``duplicate_addresses``: a graph (labeled address) in more than one split;
* ``shared_transactions``: a transaction in more than one split, after the
  split's prune map (``prune.pkl``) is applied to the training graphs.

Soft checks (reported, with the share of evaluation graphs they touch):

* ``target_exposure``: validation/test addresses that appear as a node in a
  training graph (their aggregates, not their labels, are seen in training);
* ``counterparty_overlap``: how much of an evaluation graph's neighbourhood
  (its other address nodes) also appears in training graphs. Shared
  counterparties are normal (exchanges, mixers), but a high share means the
  evaluation graph sits in a neighbourhood the model has already seen;
* ``identical_features``: evaluation graphs whose tabular feature vector
  exactly equals a training graph's (near-duplicate graphs), and how often
  the two labels agree;
* label, family and time balance per split, and evaluation families never
  seen in training.

Labels and transactions come from the graph cache index (the files are not
read for them); address nodes come from the ``<nodes>`` part of each GEXF
file. For pruned training graphs the address scan ignores the pruning, so
exposure is an upper bound there.
"""

import hashlib
import html
import json
import os
import pickle
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SPLITS = ("train", "valid", "test")
_ADDRESS_NODE = re.compile(rb'<node id="(address:[^"]*)"')


def address_key(node_id):
    return int.from_bytes(hashlib.blake2b(node_id.encode("utf-8"), digest_size=8).digest(), "big")


def address_node_keys(path):
    """Sorted unique 64-bit keys of the address nodes of a GEXF file (reads only ``<nodes>``)."""
    keys = []
    with open(path, "rb") as handle:
        for line in handle:
            if b"<edges" in line:
                break
            match = _ADDRESS_NODE.search(line)
            if match:
                keys.append(address_key(html.unescape(match.group(1).decode("utf-8"))))
    return np.unique(np.array(keys, dtype=np.uint64))


def _list(directory):
    return sorted(Path(directory, name) for name in os.listdir(directory) if name.endswith(".gexf"))


def _graph_meta(paths, index):
    from dataset.graph_cache import graph_key, transaction_key
    from dataset.split import read_label_and_transactions

    metas = []
    for path in paths:
        meta = index.get(graph_key(path))
        if meta is None:
            label, transactions = read_label_and_transactions(path)
            meta = {"label": label, "transactions": np.array(sorted(transaction_key(t) for t in transactions),
                                                             dtype=np.uint64)}
        metas.append(meta)
    return metas


def _cross_split_keys(arrays_by_split):
    """Number of keys held by graphs of more than one split."""
    per_split = [np.unique(np.concatenate(arrays)) if arrays else np.array([], np.uint64) for arrays in arrays_by_split]
    _, counts = np.unique(np.concatenate(per_split), return_counts=True)
    return int((counts > 1).sum())


def _feature_hash(row, columns):
    values = tuple(None if row.get(c) is None or (isinstance(row.get(c), float) and np.isnan(row.get(c)))
                   else round(float(row[c]), 6) for c in columns)
    return hash(values)


def audit_split(directories, cache_dir, prune_path=None, workers=4, scan_addresses=True, logger=None):
    """Audit report (a dict) of the splits in ``directories`` (``{"train": dir, "valid": dir, "test": dir}``)."""
    from evaluation.families import family_of
    from utils.labels import binary_label

    log = logger.info if logger else (lambda *args: None)
    cache_dir = Path(cache_dir)
    with open(cache_dir / "index.pkl", "rb") as handle:
        index = pickle.load(handle)
    prune = {}
    if prune_path:
        with open(prune_path, "rb") as handle:
            prune = pickle.load(handle)

    paths = {name: _list(directories[name]) for name in SPLITS}
    report = {"directories": {name: str(directories[name]) for name in SPLITS},
              "prune_map": str(prune_path) if prune_path else None, "checks": {}, "splits": {}}

    stems = Counter(path.stem for name in SPLITS for path in paths[name])
    duplicates = sorted(stem for stem, count in stems.items() if count > 1)
    report["checks"]["duplicate_addresses"] = {"count": len(duplicates), "examples": duplicates[:10]}

    metas = {name: _graph_meta(paths[name], index) for name in SPLITS}
    transactions = {}
    for name in SPLITS:
        arrays = []
        for path, meta in zip(paths[name], metas[name]):
            keys = meta["transactions"]
            if name == "train" and path.stem in prune:
                keys = np.setdiff1d(keys, prune[path.stem])
            arrays.append(keys)
        transactions[name] = arrays
    shared = _cross_split_keys([transactions[name] for name in SPLITS])
    report["checks"]["shared_transactions"] = {"count": shared}
    pruned_graphs = sum(1 for path in paths["train"] if path.stem in prune)
    report["checks"]["pruned_training_graphs"] = pruned_graphs
    log("audit: %s duplicate addresses, %s shared transactions", len(duplicates), shared)

    train_families = set()
    for name in SPLITS:
        labels = [meta["label"] for meta in metas[name]]
        families = Counter(family_of(label) for label in labels if binary_label(label) == "anomaly")
        if name == "train":
            train_families = set(families)
        binary = Counter(binary_label(label) for label in labels)
        report["splits"][name] = {
            "graphs": len(labels),
            "anomaly_share": round(binary["anomaly"] / max(1, len(labels)), 4),
            "families": len(families),
            "top_families": dict(families.most_common(10)),
            "nodes_median": float(np.median([meta.get("num_nodes", 0) for meta in metas[name]] or [0])),
            "nodes_p90": float(np.percentile([meta.get("num_nodes", 0) for meta in metas[name]] or [0], 90)),
        }
        if name != "train":
            unseen = {family: count for family, count in families.items() if family not in train_families}
            report["splits"][name]["families_unseen_in_train"] = unseen

    tabular = cache_dir / "tabular_v1.pkl"
    if tabular.exists():
        from dataset.graph_cache import graph_key
        from models.tabular.features import VISIBLE

        with open(tabular, "rb") as handle:
            stored = pickle.load(handle)
        hashes = {}
        for name in SPLITS:
            values = []
            for path, meta in zip(paths[name], metas[name]):
                row = stored.get(graph_key(path))
                values.append(None if row is None else (_feature_hash(row, VISIBLE), binary_label(meta["label"])))
            hashes[name] = values
        train_hashes = {}
        for item in hashes["train"]:
            if item:
                train_hashes.setdefault(item[0], Counter())[item[1]] += 1
        for name in ("valid", "test"):
            matches = [item for item in hashes[name] if item and item[0] in train_hashes]
            agree = sum(1 for digest, label in matches if train_hashes[digest].most_common(1)[0][0] == label)
            report["checks"].setdefault("identical_features", {})[name] = {
                "graphs": len(matches), "share": round(len(matches) / max(1, len(hashes[name])), 4),
                "label_agrees": agree, "anomalies": sum(1 for _, label in matches if label == "anomaly"),
                "without_features": sum(1 for item in hashes[name] if item is None)}

    if scan_addresses:
        report["checks"].update(_address_checks(paths, metas, workers, log))
    hard = report["checks"]["duplicate_addresses"]["count"] + report["checks"]["shared_transactions"]["count"]
    report["safe"] = hard == 0
    return report


def _address_checks(paths, metas, workers, log):
    from utils.labels import binary_label

    evaluation = {}
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        for name in ("valid", "test"):
            evaluation[name] = list(pool.map(address_node_keys, paths[name], chunksize=32))
            log("audit: scanned %s %s graphs", len(evaluation[name]), name)
        targets = {name: np.array([address_key(f"address:{path.stem}") for path in paths[name]], dtype=np.uint64)
                   for name in ("valid", "test")}
        everything = np.unique(np.concatenate(
            [targets["valid"], targets["test"]] + evaluation["valid"] + evaluation["test"]))
        seen_in_train = np.zeros(len(everything), dtype=bool)
        done = 0
        for keys in pool.map(address_node_keys, paths["train"], chunksize=32):
            position = np.searchsorted(everything, keys)
            inside = position < len(everything)
            position, keys = position[inside], keys[inside]
            seen_in_train[position[everything[position] == keys]] = True
            done += 1
            if done % 20000 == 0:
                log("audit: scanned %s/%s train graphs", done, len(paths["train"]))

    def seen(keys):
        position = np.searchsorted(everything, keys)
        return seen_in_train[position]

    checks = {"target_exposure": {}, "counterparty_overlap": {}}
    valid_nodes = np.unique(np.concatenate(evaluation["valid"])) if evaluation["valid"] else np.array([], np.uint64)
    for name in ("valid", "test"):
        labels = [binary_label(meta["label"]) for meta in metas[name]]
        exposed = seen(targets[name]) if len(targets[name]) else np.array([], bool)
        anomaly = np.array([label == "anomaly" for label in labels], dtype=bool)
        checks["target_exposure"][name] = {
            "in_train_graphs": int(exposed.sum()), "share": round(float(exposed.mean()) if len(exposed) else 0, 4),
            "anomalies": int((exposed & anomaly).sum()), "whites": int((exposed & ~anomaly).sum())}
        shares = []
        for target, keys in zip(targets[name], evaluation[name]):
            others = keys[keys != target]
            shares.append(float(seen(others).mean()) if len(others) else 0.0)
        shares = np.array(shares)
        checks["counterparty_overlap"][name] = {
            "graphs_with_any": int((shares > 0).sum()), "share_with_any": round(float((shares > 0).mean()), 4),
            "median_seen_share": round(float(np.median(shares)), 4),
            "graphs_over_half_seen": int((shares > 0.5).sum()),
            "anomaly_median_seen_share": round(float(np.median(shares[anomaly])) if anomaly.any() else 0, 4),
            "white_median_seen_share": round(float(np.median(shares[~anomaly])) if (~anomaly).any() else 0, 4)}
    test_in_valid = np.isin(targets["test"], valid_nodes)
    checks["target_exposure"]["test_in_valid_graphs"] = int(test_in_valid.sum())
    return checks


def write_report(report, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2, default=str))

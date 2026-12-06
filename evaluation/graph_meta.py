"""Graph metadata table and feature export for the paper re-validation (plan v1.1 §3; C5, C15-C17, C21).

One read-only pass over what the training runs already built, so that no later tree or evaluation job has to
touch the graph cache:

* ``runs/graph_meta.npz`` (one array per column; ``.parquet`` beside it only if pyarrow is importable; int8 flag
  columns use -1 for "not computed", e.g. no_overlap / target_exposed of train graphs): one row per split_v4 graph (train, valid, test) with
  graph_id, split, raw_label, label, family, category, source (precedence = label prefix / white source),
  source_set (every label table that names the address), white_kind, year_first/med/last, year, era_bin,
  component_id + component_size (transaction-connected components **within the split, on the transactions the
  graph kept**: pruned train graphs use their pruned record, C15), louvain_id (optional: --louvain valid/test, --louvain-train train),
  kept_tx_count, pruned, pruned_tx_count, num_nodes, num_edges, full_nodes, full_edges, sampled_transactions,
  gexf_bytes, no_overlap / shared_rows (valid + test, same rule as data/models/v7/test_shared_with_train.npz),
  target_exposed (eval target address is a counterparty of some train graph), min_ts / max_ts per kept record and
  first_block / last_block from them (optional ``--records``; C5).
* ``<features-dir>/<set>_<split>.npz`` (names, columns, raw_labels, X float64: the exact matrix train_tabular
  fits on) for the tabular feature sets
  v1, v2, v3, v4, v4a, v5 exactly as ``models/tabular/features.py`` builds them for training.
* ``reports/w1_components.json``: component size distribution per split (the C16 gate number).

Read-only: the cache ``index.pkl``, ``tabular_v*.pkl`` and records are opened directly; ``GraphCache`` is never
instantiated (its constructor rewrites ``config.json`` in the cache, C17) and ``ensure`` is never called.

``--limit N`` keeps the first N graphs (by name) of each split for a dry run; the large single-file reads still
happen in full, so the dry run measures the fixed cost and the per-graph cost separately (printed at the end).
Run from the main repository (relative ``./data`` paths) with this tree first on ``sys.path``.
"""

import argparse
import csv
import glob
import json
import logging
import math
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SPLITS = ("train", "valid", "test")
CACHE_DIR = "/mnt/mydrive/validation-model/cache_v4/v1_fanout100_seed42"
SPLIT_ROOT = "./data/assets/v2/split_v4"
REFERENCE_SCORES = "./data/models/v8/gine/v_12_0/scores_{split}.npz"
ALL_STEMS = "./data/models/v7/chain_shape_features.npz"
COUNTERPARTIES = "/mnt/mydrive/validation-model/v7_counterparties"
BLOCK_TIMES = "/mnt/mydrive/validation-model/v7_chain_span/block_times.npy"
STORED_TEST_SHARED = "./data/models/v7/test_shared_with_train.npz"
FEATURES_DIR = "/mnt/mydrive/validation-model/paper_run/features"
FEATURE_SETS = ("v1", "v2", "v3", "v4", "v4a", "v5")
TIME_COLUMNS = ("year_first", "year_med", "year_last")
COMPONENT_DEFINITION = ("transaction-connected components within each split, on the transactions each graph's record "
                        "kept (pruned train graphs: pruned record); effective_components = inverse Simpson "
                        "(sum n)^2 / sum n^2")

log = logging.getLogger("graph-meta")


# --- split membership and cache keys ---------------------------------------------------------------

def split_stems(source="npz", split_root=SPLIT_ROOT):
    """``{split: sorted stems}``. ``listdir`` reads the split folders (meta pass only); ``npz`` uses stored files:
    validation/test names of a member's scores and all 351,501 stems of the v7 counterparty table."""
    if source == "listdir":
        return {s: sorted(n[:-5] for n in os.listdir(Path(split_root) / s) if n.endswith(".gexf")) for s in SPLITS}
    out = {s: sorted(np.load(REFERENCE_SCORES.format(split=s))["names"].tolist()) for s in ("valid", "test")}
    every = set(np.load(ALL_STEMS)["stems"].tolist())
    evaluation = set(out["valid"]) | set(out["test"])
    if not evaluation <= every:
        raise ValueError("evaluation graphs missing from the stem list")
    out["train"] = sorted(every - evaluation)
    return out


def kept_keys(index_keys, stems_by_split, prune_map):
    """``{split: [cache key]}`` of the record each graph is trained/evaluated on.

    Every stem has one unpruned key ``(stem, size, mtime)``; a train graph listed in ``prune_map`` uses the pruned
    key ``unpruned + (prune_digest(pruned keys),)``, exactly as ``GraphCache.ensure`` names it.
    """
    from dataset.graph_cache import prune_digest

    keys = set(index_keys)
    base = {}
    for key in index_keys:
        if len(key) == 3:
            if key[0] in base:
                raise ValueError(f"two unpruned records for {key[0]}")
            base[key[0]] = key
    out = {}
    for split, stems in stems_by_split.items():
        chosen = []
        for stem in stems:
            key = base[stem]
            exclude = prune_map.get(stem) if split == "train" else None
            if exclude is not None and len(exclude):
                key = key + (prune_digest(exclude),)
                if key not in keys:
                    raise KeyError(f"pruned record of {stem} not in the cache index")
            chosen.append(key)
        out[split] = chosen
    return out


# --- components --------------------------------------------------------------------------------------

def components(transaction_sets):
    """Component label per graph (0 = largest) of the graph/shared-transaction graph; graphs are linked when they
    hold a common transaction key. Returns ``(labels, sizes)`` with ``sizes[label]`` descending."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(transaction_sets)
    lengths = np.array([len(t) for t in transaction_sets], dtype=np.int64)
    keys = np.concatenate([np.asarray(t, dtype=np.uint64) for t in transaction_sets]) if n else np.zeros(0, np.uint64)
    graph = np.repeat(np.arange(n, dtype=np.int64), lengths)
    order = np.argsort(keys, kind="stable")
    keys, graph = keys[order], graph[order]
    same = np.r_[False, keys[1:] == keys[:-1]] if len(keys) else np.zeros(0, bool)
    # link each occurrence to the first holder of the same key
    first = np.maximum.accumulate(np.where(~same, np.arange(len(keys)), 0)) if len(keys) else np.zeros(0, np.int64)
    rows, cols = graph[first[same]], graph[same]
    matrix = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    count, raw = connected_components(matrix, directed=False)
    sizes = np.bincount(raw, minlength=count)
    rank = np.empty(count, dtype=np.int64)
    rank[np.lexsort((np.arange(count), -sizes))] = np.arange(count)
    labels = rank[raw]
    return labels, np.sort(sizes)[::-1]


def component_summary(sizes, labels_y=None, component_labels=None):
    """Size distribution of one split's components (C16)."""
    sizes = np.asarray(sizes, dtype=np.int64)
    total = int(sizes.sum())
    out = {
        "graphs": total, "components": int(len(sizes)), "singletons": int((sizes == 1).sum()),
        "largest": int(sizes[0]) if len(sizes) else 0,
        "largest_share": float(sizes[0] / total) if total else 0.0,
        "top10_sizes": sizes[:10].tolist(),
        "top10_share": float(sizes[:10].sum() / total) if total else 0.0,
        # inverse Simpson index: number of equal-size clusters with the same concentration
        "effective_components": float(total ** 2 / (sizes.astype(float) ** 2).sum()) if total else 0.0,
        "size_quantiles_by_graph": {},
        "size_histogram": {},
    }
    per_graph = np.repeat(sizes, sizes)
    for q in (0.5, 0.9, 0.99):
        out["size_quantiles_by_graph"][f"p{int(q * 100)}"] = int(np.quantile(per_graph, q)) if total else 0
    for lo, hi in ((1, 1), (2, 10), (11, 100), (101, 1000), (1001, 10 ** 12)):
        m = (sizes >= lo) & (sizes <= hi)
        out["size_histogram"][f"{lo}-{hi if hi < 10 ** 12 else 'inf'}"] = {
            "components": int(m.sum()), "graphs": int(sizes[m].sum())}
    if labels_y is not None and component_labels is not None:
        y = np.asarray(labels_y, dtype=bool)
        largest = np.asarray(component_labels) == 0
        out["largest_anomalies"] = int((largest & y).sum())
        out["largest_whites"] = int((largest & ~y).sum())
        out["anomalies_in_components_with_both_classes"] = int(_mixed(component_labels, y))
    return out


def _mixed(component_labels, y):
    labels = np.asarray(component_labels)
    has_pos = np.bincount(labels, weights=y.astype(float)) > 0
    has_neg = np.bincount(labels, weights=(~y).astype(float)) > 0
    return y[(has_pos & has_neg)[labels]].sum()


def louvain(transaction_sets, seed=42, max_group=100):
    """Group id per graph from the split's own Louvain procedure (``dataset/split.py``), run on these graphs only."""
    from dataset.split import _louvain_groups

    groups, _ = _louvain_groups([set(np.asarray(t).tolist()) for t in transaction_sets], seed, max_group)
    out = np.full(len(transaction_sets), -1, dtype=np.int64)
    for gid, group in enumerate(sorted(groups, key=lambda g: (-len(g), g[0]))):
        out[group] = gid
    return out


# --- labels, sources, years ---------------------------------------------------------------------------

def era_bin(years):
    """Bin index of ``evaluation/time_match.py`` (-1 = unknown year)."""
    from evaluation.time_match import YEAR_BINS

    years = np.asarray(years, dtype=np.float64)
    return np.where(np.isnan(years), -1,
                    np.clip(np.digitize(np.nan_to_num(years), YEAR_BINS) - 1, 0, len(YEAR_BINS) - 2)).astype(np.int64)


def source_tables(external="./data/external", bitcoinheist="./data/BitcoinHeistData.csv"):
    """``(anomaly_sources, white_sources, hard_whites)``: address -> set of label sources naming it.

    Sources: the merged tables (BitcoinHeist CSV, Ransomwhere, extra_labels_v2/v3, hard_whites_v3) and the raw
    inputs they were built from (Conti CSVs, Real-CATS CB/BB, WatchYourBack, GraphSense packs), so addresses that the
    merge skipped as duplicates still show every source.
    """
    from index import external_labels as ext
    from utils.label_sources import read_ransomwhere

    anomaly, white = defaultdict(set), defaultdict(set)
    with open(bitcoinheist, newline="") as handle:
        for row in csv.reader(handle):
            if row and row[-1] not in ("label", "white"):
                anomaly[row[0]].add("bitcoinheist")
    for address in read_ransomwhere(f"{external}/ransomwhere/ransomwhere.json"):
        anomaly[address].add("ransomwhere")
    for name in ("extra_labels_v2.json", "extra_labels_v3.json"):
        for row in json.load(open(f"{external}/{name}"))["labels"]:
            anomaly[row["address"]].add(row["source"])
    hard = {}
    for row in json.load(open(f"{external}/hard_whites_v3.json"))["labels"]:
        white[row["address"]].add(row["source"])
        hard[row["address"]] = (row["white_category"], row["source"])
    raw = [("conti", lambda: [{"address": a} for a, *_ in ext.read_conti(f"{external}/conti")], anomaly),
           ("realcats", lambda: ext.read_realcats(f"{external}/realcats/CB.tsv", None), anomaly),
           ("realcats", lambda: ext.read_realcats_benign(f"{external}/realcats_benign/BB.tsv", None), white)]
    for directory in sorted(glob.glob(f"{external}/watchyourback_*")):
        raw.append(("wyb", lambda d=directory: ext.read_watchyourback(d), None))
    for directory in sorted(glob.glob(f"{external}/graphsense_*")):
        raw.append(("graphsense", lambda d=directory: ext.read_graphsense_v3(d), None))
    raw.append(("graphsense", lambda: ext.read_graphsense(f"{external}/graphsense"), anomaly))
    for source, reader, target in raw:
        try:
            rows = reader()
        except Exception as exc:  # noqa: BLE001 - a missing raw source only narrows source_set
            log.warning("source %s skipped: %s", source, exc)
            continue
        parts = [(rows, target)] if target is not None else [(rows[0], anomaly), (rows[1], white)]
        for part, into in parts:
            for row in part:
                into[row["address"]].add(source)
    return anomaly, white, hard


def white_batches(asset_root="./data/assets/v2"):
    """address -> white sampling batch (scan / scan_topupN white lists), as data/models/audit/origin_breakdown.py."""
    root = Path(asset_root)
    batch = {}
    paths = [root / "scan/white_addresses.json", *sorted(root.glob("scan_topup*/white_*.json")),
             *sorted(root.glob("scan_topup*/provider_white_*.json"))]
    for path in paths:
        if not path.exists():
            continue
        name = "scan" if path.parent.name == "scan" else f"{path.parent.name}/{path.stem}"
        for address in json.loads(path.read_text())["addresses"]:
            batch.setdefault(address, name)
    return batch


# --- counterparties: no-overlap and target exposure ---------------------------------------------------

def _chunks(directory, prefix):
    return [p for p in sorted(glob.glob(f"{directory}/{prefix}_*.npz")) if ".tmp." not in p]


def train_counterparty_hashes(train_stems, directory=COUNTERPARTIES, max_chunks=None):
    """Sorted unique counterparty hashes of the train graphs (rows honour split_v4 pruning, as extracted)."""
    keep = set(train_stems)
    parts = []
    for path in _chunks(directory, "train")[:max_chunks]:
        z = np.load(path)
        stems = z["stems"].tolist()
        keep_graph = np.array([s in keep for s in stems])
        rows = np.repeat(keep_graph, np.diff(z["offsets"]))
        parts.append(np.unique(z["hash"][rows]))
        log.info("counterparties %s: %d graphs, %d distinct", os.path.basename(path), len(stems), len(parts[-1]))
    return np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.uint64)


def shared_rows(split, train_hashes, directory=COUNTERPARTIES, max_chunks=None):
    """stem -> number of counterparty rows also among the train counterparties (same rule as
    ``validate_degree_model.shared_with_train``; no_overlap = 0)."""
    out = {}
    if not len(train_hashes):
        return out
    for path in _chunks(directory, split)[:max_chunks]:
        z = np.load(path)
        n = len(z["stems"])
        gidx = np.repeat(np.arange(n), np.diff(z["offsets"]))
        h = z["hash"]
        k = np.minimum(np.searchsorted(train_hashes, h), len(train_hashes) - 1)
        counts = np.bincount(gidx, weights=train_hashes[k] == h, minlength=n)
        out.update(zip(z["stems"].tolist(), counts.astype(np.int64).tolist()))
    return out


def exposed(stems, train_hashes):
    """Is the graph's target address a counterparty of some train graph (hash of the address string)?"""
    sys.path.insert(0, "data/models/v7")
    from extract_counterparties import address_hash

    if not len(train_hashes):
        return np.zeros(len(stems), dtype=bool)
    h = np.array([address_hash(s) for s in stems], dtype=np.uint64)
    k = np.minimum(np.searchsorted(train_hashes, h), len(train_hashes) - 1)
    return train_hashes[k] == h


# --- records ----------------------------------------------------------------------------------------

def record_times(cache_dir, keys):
    """``(min_ts, max_ts)`` of the kept edges of every record (0 timestamps = unknown are ignored)."""
    import torch

    from dataset.graph_cache import record_name

    lo, hi = np.full(len(keys), np.nan), np.full(len(keys), np.nan)
    for i, key in enumerate(keys):
        ts = torch.load(Path(cache_dir) / record_name(key), weights_only=True)["timestamp"].numpy()
        ts = ts[ts > 0]
        if ts.size:
            lo[i], hi[i] = float(ts.min()), float(ts.max())
    return lo, hi


def heights(unix, block_times):
    """Height of the last block whose (monotonised) header time is <= ``unix``; NaN stays NaN."""
    times = np.maximum.accumulate(block_times)
    out = np.searchsorted(times, np.nan_to_num(unix), side="right") - 1.0
    out[np.isnan(unix)] = np.nan
    return out


# --- feature export -----------------------------------------------------------------------------------

def load_feature_rows(cache_dir, feature_set):
    path = Path(cache_dir) / ("tabular_v1.pkl" if feature_set == "v1" else f"tabular_{feature_set}.pkl")
    with open(path, "rb") as handle:
        return pickle.load(handle)


def export_features(keys_by_split, cache_dir, out_dir, split_root=SPLIT_ROOT, dry=False, labels_by_split=None):
    """Write ``<set>_<split>.npz`` for every tabular feature set; returns ``{split: {stem: (year_first, med, last)}}``."""
    from models.tabular.features import CHAIN_TABLES, chain_rows, feature_columns, to_matrix

    out_dir = Path(out_dir)
    if not dry:
        out_dir.mkdir(parents=True, exist_ok=True)
    years, v3_rows, written = {}, {}, []
    for feature_set in ("v1", "v2", "v3"):
        started = time.time()
        stored = load_feature_rows(cache_dir, feature_set)
        log.info("tabular_%s.pkl: %d rows, %.0f s", feature_set, len(stored), time.time() - started)
        for split, keys in keys_by_split.items():
            missing = [k for k in keys if k not in stored]
            if missing:
                raise KeyError(f"{len(missing)} {split} graphs lack {feature_set} features (e.g. {missing[0]})")
            rows = [stored[k] for k in keys]
            if feature_set == "v1":
                years[split] = {k[0]: tuple(r.get(c, np.nan) for c in TIME_COLUMNS) for k, r in zip(keys, rows)}
            if feature_set == "v3":
                v3_rows[split] = rows
            x, columns = to_matrix(rows, False, feature_set)
            written.append(_save(out_dir, feature_set, split, keys, x, columns, dry,
                                 (labels_by_split or {}).get(split)))
        del stored
    for feature_set in ("v4", "v4a", "v5"):
        for split, keys in keys_by_split.items():
            stems = [k[0] for k in keys]
            extra = chain_rows(Path(split_root) / split, feature_set, stems)
            rows = [{**a, **b} for a, b in zip(v3_rows[split], extra)]
            x, columns = to_matrix(rows, False, feature_set)
            assert columns == list(feature_columns(feature_set))
            written.append(_save(out_dir, feature_set, split, keys, x, columns, dry,
                                 (labels_by_split or {}).get(split)))
    log.info("feature export: %d files %s", len(written), "(dry run, nothing written)" if dry else str(out_dir))
    return years, written


def _save(out_dir, feature_set, split, keys, x, columns, dry, labels=None):
    path = out_dir / f"{feature_set}_{split}.npz"
    if not dry:
        np.savez(path, names=np.array([k[0] for k in keys]), columns=np.array(columns),
                 raw_labels=np.array(labels if labels is not None else [], dtype=str), X=np.asarray(x, dtype=np.float64))
    return {"set": feature_set, "split": split, "rows": int(x.shape[0]), "columns": int(x.shape[1]),
            "nan_share": float(np.isnan(x).mean()) if x.size else 0.0, "path": str(path)}


# --- main ---------------------------------------------------------------------------------------------

def build(args):
    from dataset.graph_cache import load_prune_map
    from evaluation.families import WHITE, category_of, family_of, source_of

    timings = {}
    t0 = time.time()
    stems = split_stems(args.split_source)
    if args.limit:
        stems = {s: v[:args.limit] for s, v in stems.items()}
    log.info("graphs: %s", {s: len(v) for s, v in stems.items()})
    t = time.time()
    with open(Path(args.cache_dir) / "index.pkl", "rb") as handle:
        index = pickle.load(handle)
    timings["read_index"] = time.time() - t
    prune_map = load_prune_map(Path(SPLIT_ROOT) / "prune.pkl")
    keys = kept_keys(list(index), stems, prune_map)

    t = time.time()
    rows, summaries = [], {}
    for split in SPLITS:
        metas = [index[k] for k in keys[split]]
        labels, sizes = components([m["transactions"] for m in metas])
        y = np.array([m["label"] != WHITE for m in metas])
        summaries[split] = component_summary(sizes, y, labels)
        want = args.louvain_train if split == "train" else args.louvain
        started = time.time()
        lou = louvain([m["transactions"] for m in metas]) if want else None
        if want:
            timings[f"louvain_{split}"] = time.time() - started
            groups = np.bincount(lou)
            summaries[split].update({"louvain_groups": int(len(groups)),
                                     "louvain_largest_share": float(groups.max() / len(lou)),
                                     "louvain_effective_groups": float(len(lou) ** 2 / (groups.astype(float) ** 2).sum())})
        for i, (key, meta) in enumerate(zip(keys[split], metas)):
            raw = meta["label"]
            rows.append({
                "graph_id": key[0], "split": split, "raw_label": raw, "label": int(raw != WHITE),
                "family": family_of(raw), "category": category_of(raw) if raw != WHITE else WHITE,
                "component_id": int(labels[i]), "component_size": int(sizes[labels[i]]),
                "louvain_id": int(lou[i]) if lou is not None else -1,
                "kept_tx_count": int(len(meta["transactions"])), "pruned": len(key) == 4,
                "pruned_tx_count": int(meta.get("pruned_transactions", 0)),
                "num_nodes": meta["num_nodes"], "num_edges": meta["num_edges"], "full_nodes": meta["full_nodes"],
                "full_edges": meta["full_edges"], "sampled_transactions": meta["sampled_transactions"],
                "has_target": bool(meta["has_target"]), "gexf_bytes": int(key[1]),
            })
    timings["components"] = time.time() - t
    del index

    t = time.time()
    labels_by_split = {split: [r["raw_label"] for r in rows if r["split"] == split] for split in SPLITS}
    years, feature_files = export_features(keys, args.cache_dir, args.features_dir, dry=args.dry_export,
                                           labels_by_split=labels_by_split)
    timings["features"] = time.time() - t

    t = time.time()
    anomaly_src, white_src, hard = source_tables()
    batches = white_batches() if args.white_batches else {}
    timings["sources"] = time.time() - t

    t = time.time()
    train_hashes = (train_counterparty_hashes(stems["train"], max_chunks=args.counterparty_chunks)
                    if args.counterparties else np.zeros(0, np.uint64))
    shared = {s: shared_rows(s, train_hashes, max_chunks=args.counterparty_chunks) for s in ("valid", "test")} if args.counterparties else {}
    timings["counterparties"] = time.time() - t

    t = time.time()
    times = {}
    if args.records:
        block_times = np.load(BLOCK_TIMES)
        for split in SPLITS:
            lo, hi = record_times(args.cache_dir, keys[split])
            times[split] = (lo, hi, heights(lo, block_times), heights(hi, block_times))
    timings["records"] = time.time() - t

    position = defaultdict(int)
    for row in rows:
        split, stem = row["split"], row["graph_id"]
        i = position[split]
        position[split] += 1
        yf, ym, yl = years[split][stem]
        row.update({"year_first": yf, "year_med": ym, "year_last": yl,
                    "year": math.floor(ym) if not np.isnan(ym) else -1, "era_bin": int(era_bin([ym])[0])})
        if row["label"]:
            row["source"] = source_of(row["raw_label"])
            row["white_kind"] = ""
        else:
            kind, src = hard.get(stem, ("block_sampled", "block_sample"))
            row["source"], row["white_kind"] = src, kind
            if stem not in hard:
                white_src.setdefault(stem, set()).add("block_sample")
        row["white_batch"] = batches.get(stem, "") if not row["label"] else ""
        row["source_set"] = "|".join(sorted({f"a:{s}" for s in anomaly_src.get(stem, ())}
                                            | {f"w:{s}" for s in white_src.get(stem, ())}))
        if split != "train" and shared:
            row["shared_rows"] = int(shared[split].get(stem, -1))
            row["no_overlap"] = row["shared_rows"] == 0
        else:
            row["shared_rows"], row["no_overlap"] = -1, None
        if times:
            lo, hi, first, last = (a[i] for a in times[split])
            row.update({"min_ts": lo, "max_ts": hi, "first_block": first, "last_block": last})
    if args.counterparties:
        for split in ("valid", "test"):
            flags = exposed([r["graph_id"] for r in rows if r["split"] == split], train_hashes)
            for row, flag in zip((r for r in rows if r["split"] == split), flags):
                row["target_exposed"] = bool(flag)
    timings["total"] = time.time() - t0
    return rows, summaries, feature_files, timings


def _column_array(values):
    """One npz array per column: str -> unicode, bool/None -> int8 (1/0, -1 = not computed), int, float."""
    present = [v for v in values if v is not None]
    if present and all(isinstance(v, str) for v in present):
        return np.array(["" if v is None else v for v in values])
    if present and all(isinstance(v, (bool, np.bool_)) for v in present):
        return np.array([-1 if v is None else int(v) for v in values], dtype=np.int8)
    if present and all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in present):
        return np.array([-1 if v is None else v for v in values], dtype=np.int64)
    return np.array([np.nan if v is None else v for v in values], dtype=np.float64)


def write_table(rows, columns, path):
    """``<stem>.npz`` (one array per column; always) and ``<stem>.parquet`` when pyarrow is importable."""
    path = Path(path)
    stem = path.with_suffix("") if path.suffix in (".npz", ".parquet") else path
    arrays = {c: _column_array([row.get(c) for row in rows]) for c in columns}
    np.savez_compressed(stem.with_suffix(".npz"), **arrays)
    written = [str(stem.with_suffix(".npz"))]
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        log.info("pyarrow not importable: parquet skipped, wrote %s", written[0])
        return written
    pq.write_table(pa.table({c: list(a) for c, a in arrays.items()}), stem.with_suffix(".parquet"))
    written.append(str(stem.with_suffix(".parquet")))
    return written


def check_against_stored(rows):
    """Cross-checks against stored artefacts (split_report counts, stored test no-overlap)."""
    out = {}
    report = json.load(open(Path(SPLIT_ROOT) / "split_report.json"))
    for split in SPLITS:
        got = Counter(r["raw_label"] for r in rows if r["split"] == split)
        expected = report["splits"][split]["families"]
        out[f"{split}_families_match_split_report"] = all(got.get(k, 0) == v for k, v in expected.items()) and \
            sum(got.values()) == report["splits"][split]["graphs"]
    if os.path.exists(STORED_TEST_SHARED) and any(r.get("shared_rows", -1) >= 0 for r in rows if r["split"] == "test"):
        z = np.load(STORED_TEST_SHARED)
        stored = dict(zip(z["names"].tolist(), z["shared"].tolist()))
        mine = {r["graph_id"]: r["shared_rows"] for r in rows if r["split"] == "test"}
        out["test_shared_rows_equal_stored"] = all(stored[k] == v for k, v in mine.items())
        out["test_no_overlap"] = int(sum(1 for v in mine.values() if v == 0))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=0, help="first N graphs per split (dry run)")
    parser.add_argument("--split-source", choices=("npz", "listdir"), default="npz")
    parser.add_argument("--cache-dir", default=CACHE_DIR)
    parser.add_argument("--features-dir", default=FEATURES_DIR)
    parser.add_argument("--dry-export", action="store_true", help="build feature matrices but write nothing")
    parser.add_argument("--records", action="store_true", help="read every kept record for min/max timestamps (C5)")
    parser.add_argument("--counterparties", action="store_true", help="v7 counterparty pass: no_overlap, exposure")
    parser.add_argument("--counterparty-chunks", type=int, default=None, help="limit train chunks (dry run)")
    parser.add_argument("--louvain", action="store_true", help="Louvain group ids within valid and test")
    parser.add_argument("--louvain-train", action="store_true",
                        help="Louvain group ids within train too (same code, seed 42, max_group 100, kept transactions)")
    parser.add_argument("--white-batches", action="store_true", help="read the white sample lists (scan dirs)")
    parser.add_argument("--components-only", action="store_true")
    parser.add_argument("--out", default="runs/graph_meta.npz",
                        help="npz always (one array per column); a .parquet beside it only if pyarrow is importable")
    parser.add_argument("--components-out", default="reports/w1_components.json")
    parser.add_argument("--dry-out", default=None, help="with --limit: write the small table here")
    parser.add_argument("--report", default=None, help="JSON with timings and checks")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if args.components_only:
        return components_only(args)
    rows, summaries, files, timings = build(args)
    checks = check_against_stored(rows) if not args.limit else {}
    columns = list(dict.fromkeys(c for row in rows for c in row))
    written = (write_table(rows, columns, args.out) if not args.limit
               else write_table(rows, columns, args.dry_out) if args.dry_out else None)
    if not args.limit:
        Path(args.components_out).write_text(json.dumps({"definition": COMPONENT_DEFINITION, "splits": summaries},
                                                        indent=2))
    report = {"limit": args.limit, "graphs": len(rows), "timings_s": {k: round(v, 1) for k, v in timings.items()},
              "checks": checks, "feature_files": files, "columns": columns, "table": written,
              "components": summaries}
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2, default=str))
    log.info("%s", json.dumps({k: report[k] for k in ("graphs", "timings_s", "checks")}, default=str))
    return rows, report


def components_only(args):
    """The C16 gate number: component size distribution per split, nothing else."""
    from dataset.graph_cache import load_prune_map
    from evaluation.families import WHITE

    stems = split_stems(args.split_source)
    with open(Path(args.cache_dir) / "index.pkl", "rb") as handle:
        index = pickle.load(handle)
    keys = kept_keys(list(index), stems, load_prune_map(Path(SPLIT_ROOT) / "prune.pkl"))
    out = {"definition": COMPONENT_DEFINITION, "cache_index": str(Path(args.cache_dir) / "index.pkl"), "splits": {}}
    for split in ("test", "valid", "train"):
        metas = [index[k] for k in keys[split]]
        labels, sizes = components([m["transactions"] for m in metas])
        out["splits"][split] = component_summary(sizes, [m["label"] != WHITE for m in metas], labels)
        if (args.louvain and split != "train") or (args.louvain_train and split == "train"):
            lou = louvain([m["transactions"] for m in metas])
            ls = np.bincount(lou)
            out["splits"][split]["louvain_groups"] = int(len(ls))
            out["splits"][split]["louvain_largest_share"] = float(ls.max() / len(lou))
            out["splits"][split]["louvain_effective_groups"] = float(len(lou) ** 2 / (ls.astype(float) ** 2).sum())
        log.info("%s: %s", split, {k: out["splits"][split][k] for k in
                                   ("graphs", "components", "largest", "largest_share", "effective_components")})
    Path(args.components_out).write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()

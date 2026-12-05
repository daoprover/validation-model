"""Data-flow checks for the per-node chain table (v8, read-only).

1. index pass: every graph verified against its cached record (status 0), one labeled address per
   graph, no address node missing from the chain tables, node counts equal to the cache's;
2. independent cross-check with the v7 counterparty rows (extract_counterparties.py, another parser):
   a record's address nodes must all be counterparties of the graph, and for graphs without fanout
   sampling the two sets must be identical;
3. table: stems cover the split, offsets match the pass, statistics only on address nodes other
   than the labeled one, values in range and equal to the chain tables for a sample of nodes;
4. loader: ``typed_chain`` inputs of a sample of graphs have the right shape and flags.
Output: data/models/v8/validate_node_chain.json; exit code 1 on any failed check.
"""
import glob
import json
import logging
import os
import sys

from pathlib import Path

import numpy as np
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, ".")
sys.path.insert(0, "data/models/v8")
from build_node_chain_features import chunk_files, node_features
from dataset.graph_cache import CachedGraphDataset, node_feature_dim
from dataset.node_chain import NODE_CHAIN_COLUMNS, NODE_CHAIN_INDEX, NODE_CHAIN_TABLE, node_chain_dir
from models.gnn.gat.hyperparams import GatHyperParams
from models.gnn.gat.train_gat import cached_dataset, graph_cache, prune_map

# The two environment variables exist for trial runs on a partial pass; the loader check is then skipped.
INDEX_DIR = os.environ.get("NODE_CHAIN_INDEX", "/mnt/mydrive/validation-model/v8_node_chain")
TABLE_DIR = os.environ.get("NODE_CHAIN_TABLE_DIR")
COUNTERPARTIES = "/mnt/mydrive/validation-model/v7_counterparties"
DEGREE = "/mnt/mydrive/validation-model/v7_chain_degree"
SPAN = "/mnt/mydrive/validation-model/v7_chain_span/span.npz"


def main():
    logging.basicConfig(level=logging.WARNING)
    logger = logging.getLogger("validate-node-chain")
    checks, info = {}, {}

    def check(name, ok, detail=None):
        checks[name] = bool(ok)
        if detail is not None:
            info[name] = detail
        print(("PASS" if ok else "FAIL"), name, "" if detail is None else detail, flush=True)

    hp = GatHyperParams("models/gnn/gine/hyperparams_v5_f3.json")
    cache = graph_cache(hp, logger)
    encoder = LabelEncoder().fit(["anomaly", "white"])
    data = {s: cached_dataset(hp, getattr(hp.dataset, s), encoder, logger, cache) for s in ("test", "valid", "train")}
    cache_nodes, sampled = {}, {}
    for dataset in data.values():
        for key, meta in zip(dataset.keys, dataset.meta):
            cache_nodes[key[0]] = meta["num_nodes"]
            sampled[key[0]] = meta["sampled_transactions"] > 0

    # 1. the index pass
    targets = np.load(f"{DEGREE}/targets.npy", mmap_mode="r")
    stems, nodes_of, failed, unknown, labeled_bad, graph_nodes = [], {}, 0, 0, 0, {}
    address_sets = {}
    for path in chunk_files(INDEX_DIR):
        z = np.load(path)
        chunk_stems, offsets, kind, index = z["stems"].tolist(), z["offsets"], z["kind"], z["index"]
        stems.extend(chunk_stems)
        failed += int(np.count_nonzero(z["status"]))
        unknown += int(((kind == 0) & (index < 0)).sum())
        labeled = np.add.reduceat((kind == 2).astype(np.int64), offsets[:-1]) if len(kind) else np.zeros(0)
        labeled_bad += int((labeled != 1).sum())
        for i, stem in enumerate(chunk_stems):
            graph_nodes[stem] = int(offsets[i + 1] - offsets[i])
            rows = index[offsets[i]:offsets[i + 1]]
            address_sets[stem] = np.unique(rows[rows >= 0])
    check("index_pass_covers_split", set(stems) == set(cache_nodes) and len(stems) == len(set(stems)),
          {"graphs": len(stems), "cache": len(cache_nodes)})
    check("every_graph_verified_against_cache", failed == 0, failed)
    check("one_labeled_address_per_graph", labeled_bad == 0, labeled_bad)
    check("every_address_node_in_chain_tables", unknown == 0, unknown)
    check("node_counts_equal_cache", all(graph_nodes[s] == cache_nodes[s] for s in stems),
          {"nodes": int(sum(graph_nodes.values()))})

    # 2. cross-check with the v7 counterparty rows
    compared = subset_bad = equal_bad = unsampled = 0
    for path in sorted(glob.glob(f"{COUNTERPARTIES}/*.npz")):
        z = np.load(path)
        offsets, hashes = z["offsets"], z["hash"]
        position = np.searchsorted(targets, hashes)
        for i, stem in enumerate(z["stems"].tolist()):
            if stem not in address_sets:
                continue
            counterparties = np.unique(position[offsets[i]:offsets[i + 1]])
            nodes = address_sets[stem]
            compared += 1
            subset_bad += int(not np.isin(nodes, counterparties, assume_unique=True).all())
            if not sampled[stem]:
                unsampled += 1
                equal_bad += int(not np.array_equal(nodes, counterparties))
    check("address_nodes_are_counterparties", compared == len(stems) and subset_bad == 0,
          {"compared": compared, "not_subset": subset_bad})
    check("unsampled_graphs_hold_every_counterparty", unsampled > 0 and equal_bad == 0,
          {"unsampled_graphs": unsampled, "different": equal_bad})

    # 3. the table
    directory = Path(TABLE_DIR) if TABLE_DIR else node_chain_dir(hp.dataset.train)
    table = np.load(directory / NODE_CHAIN_TABLE, mmap_mode="r")
    table_index = np.load(directory / NODE_CHAIN_INDEX)
    t_stems, t_offsets = table_index["stems"].tolist(), table_index["offsets"]
    check("table_covers_split", set(t_stems) == set(stems) and len(t_stems) == len(stems) and
          int(t_offsets[-1]) == len(table) and table.shape[1] == len(NODE_CHAIN_COLUMNS), list(table.shape))
    check("table_offsets_equal_pass", all(int(t_offsets[i + 1] - t_offsets[i]) == graph_nodes[s]
                                          for i, s in enumerate(t_stems)))
    degree, span = np.load(f"{DEGREE}/degree.npz"), np.load(SPAN)
    tx, recv, first, last = degree["tx"], degree["recv"], span["first"], span["last"]
    position, value_bad, zero_bad, range_bad, checked = 0, 0, 0, 0, 0
    for path in chunk_files(INDEX_DIR):
        z = np.load(path)
        index, kind = z["index"], z["kind"]
        rows = np.asarray(table[position:position + len(index)], dtype=np.float32)
        position += len(index)
        known = index >= 0
        zero_bad += int(np.count_nonzero(rows[~known]))
        sample = np.flatnonzero(known)[::97]
        expected = node_features(index[sample], tx, recv, first, last).astype(np.float16).astype(np.float32)
        value_bad += int((rows[sample] != expected).sum())
        checked += len(sample)
        k = rows[known]
        range_bad += int(((k[:, 0] < 0.69) | (k[:, 2] < 0) | (k[:, 3] < 0) | (k[:, 3] > 1) | (k[:, 1] > k[:, 0])).sum())
    check("statistics_only_on_counterparty_nodes", zero_bad == 0, zero_bad)
    check("table_values_equal_chain_tables", value_bad == 0, {"nodes_checked": checked, "different": value_bad})
    check("table_values_in_range", range_bad == 0, range_bad)

    # 4. the loader
    loader_bad, graphs = 0, 0
    for name, dataset in ({} if TABLE_DIR else data).items():
        chained = CachedGraphDataset(getattr(hp.dataset, name), encoder, cache, logger=logger, node_features="typed_chain",
                                     edge_direction="both", workers=4, prune=prune_map(hp), graph_features="v3")
        rng = np.random.default_rng(0)
        for idx in rng.choice(len(chained), size=200, replace=False).tolist():
            item = chained[idx]
            known = item.x[:, -1] == 1
            is_transaction, is_labeled = item.x[:, 5] == 1, item.x[:, 6] == 1
            ok = (item.x.size(1) == node_feature_dim("typed_chain") and bool((known == (~is_transaction & ~is_labeled)).all())
                  and float(item.x[~known, 7:].abs().sum()) == 0.0 and bool((item.x[known, 7] >= 0.69).all()))
            loader_bad += int(not ok)
            graphs += 1
    if not TABLE_DIR:
        check("loader_inputs_consistent", loader_bad == 0 and graphs > 0, {"graphs": graphs, "bad": loader_bad})

    bad = [name for name, ok in checks.items() if not ok]
    if not TABLE_DIR:
        json.dump({"checks": checks, "info": info, "failed": bad},
                  open("data/models/v8/validate_node_chain.json", "w"), indent=2, default=str)
    print("RESULT:", "OK" if not bad else f"FAILED {bad}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

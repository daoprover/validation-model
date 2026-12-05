"""Name the nodes of every cached split_v4 record (v8; one read-only pass over the GEXF files).

A cached record (dataset/graph_cache.py) keeps node features and edges but not node ids. To give
every address node its chain-wide statistics (v7_chain_degree, v7_chain_span) we need to know which
address each record node is. For each graph of the split:
1. stream the GEXF line by line (node ids in file order, edges as index pairs, as parse_gexf does);
2. select nodes exactly as the cache did (graph_cache.select_nodes: the seeded fanout sample), then
   prune as the split's prune map says (graph_cache.prune_masks);
3. verify against the cached record that training loads: node types, the labeled address's position
   and the whole edge index must be identical, otherwise the graph is marked failed;
4. hash the address ids (extract_counterparties.address_hash) and look them up in
   v7_chain_degree/targets.npy.
Output, one npz per chunk of graphs in --out (resumable):
  stems, offsets (node ranges per graph), status uint8 per graph (0 ok),
  kind uint8 per node (0 address, 1 transaction, 2 labeled address),
  index int32 per node (row of targets.npy; -1 for transactions, the labeled address and unknowns).
Usage: python data/models/v8/node_chain_index.py [--workers 10]
"""
import argparse
import hashlib
import html
import json
import logging
import os
import re
import sys
import time
from array import array
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
from dataset.graph_cache import prune_masks, select_nodes

ADDRESS, TRANSACTION, LABELED = 0, 1, 2
OK, BAD_NODES, BAD_TYPES, BAD_TARGET, BAD_EDGES, ERROR = 0, 1, 2, 3, 4, 5
_NODE = re.compile(rb'<node id="([^"]*)"')
_EDGE = re.compile(rb'<edge source="([^"]+)" target="([^"]+)"')


def _hash(data):
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big")


def parse_nodes_and_edges(path):
    """``(index of node id, node_type uint8, hash uint64, source, destination)`` in ``parse_gexf`` order.

    Hashes: ``address_hash`` of the address for address nodes, ``transaction_key`` of the node id for
    transaction nodes.
    """
    index = {}
    types, hashes = bytearray(), array("Q")
    source, destination = array("q"), array("q")

    def node_index(node_id):
        position = index.get(node_id)
        if position is None:
            position = index[node_id] = len(types)
            if node_id.startswith(b"transaction:"):
                types.append(1)
                hashes.append(_hash(node_id))
            else:
                types.append(0)
                hashes.append(_hash(node_id[8:] if node_id.startswith(b"address:") else node_id))
        return position

    def clean(node_id):
        return html.unescape(node_id.decode("utf-8")).encode("utf-8") if b"&" in node_id else node_id

    in_edges = False
    with open(path, "rb") as handle:
        for line in handle:
            stripped = line.lstrip()
            if stripped.startswith(b"<edge "):
                match = _EDGE.match(stripped)
                source.append(node_index(clean(match.group(1))))
                destination.append(node_index(clean(match.group(2))))
            elif not in_edges:
                if stripped.startswith(b"<node "):
                    node_index(clean(_NODE.match(stripped).group(1)))
                elif stripped.startswith(b"<edges"):
                    in_edges = True
    return (index, np.frombuffer(bytes(types), dtype=np.uint8), np.frombuffer(hashes, dtype=np.uint64),
            np.frombuffer(source, dtype=np.int64), np.frombuffer(destination, dtype=np.int64))


def name_nodes(path, stem, max_tx_fanout, seed, exclude=None):
    """``(kind, hash, target, source, destination)`` of the record the cache builds for this graph."""
    index, node_type, hashes, source, destination = parse_nodes_and_edges(path)
    if not len(node_type):
        raise ValueError(f"Graph is empty: {path}")
    target = index.get(f"address:{stem}".encode("utf-8"), -1)
    del index
    keep_edge, keep_node, _ = select_nodes(node_type, source, destination, target, stem, max_tx_fanout, seed)
    new_index = np.cumsum(keep_node) - 1
    node_type, hashes = node_type[keep_node], hashes[keep_node]
    source, destination = new_index[source[keep_edge]], new_index[destination[keep_edge]]
    target = int(new_index[target]) if target >= 0 else -1
    if exclude is not None and len(exclude):
        keep_edge, keep_node = prune_masks(node_type, source, destination, target, hashes[node_type == 1],
                                           set(int(k) for k in exclude))
        new_index = np.cumsum(keep_node) - 1
        node_type, hashes = node_type[keep_node], hashes[keep_node]
        source, destination = new_index[source[keep_edge]], new_index[destination[keep_edge]]
        target = int(new_index[target]) if target >= 0 else -1
    kind = node_type.copy()
    if target >= 0:
        kind[target] = LABELED
    return kind, hashes, target, source, destination


def _one(task):
    path, stem, record_path, max_tx_fanout, seed, exclude = task
    record = torch.load(record_path, weights_only=True)
    record_type = record["node_type"].numpy()
    record_target = int(record["target"])

    def failed(status):
        kind = record_type.astype(np.uint8).copy()
        if record_target >= 0:
            kind[record_target] = LABELED
        return stem, status, kind, np.zeros(len(kind), dtype=np.uint64)

    try:
        kind, hashes, target, source, destination = name_nodes(path, stem, max_tx_fanout, seed, exclude)
    except Exception as exc:  # noqa: BLE001 - reported per graph; the pass continues
        print(f"ERROR {stem}: {type(exc).__name__}: {exc}"[:300], flush=True)
        return failed(ERROR)
    if len(kind) != len(record_type):
        return failed(BAD_NODES)
    if not np.array_equal(kind == TRANSACTION, record_type == 1):
        return failed(BAD_TYPES)
    if target != record_target:
        return failed(BAD_TARGET)
    edge_index = record["edge_index"].numpy()
    if edge_index.shape[1] != len(source) or not (np.array_equal(edge_index[0], source)
                                                  and np.array_equal(edge_index[1], destination)):
        return failed(BAD_EDGES)
    return stem, OK, kind, hashes


def split_tasks(hyperparams_path, logger):
    """Per split part: ``[(path, stem, record path, fanout, seed, prune keys or None, file size)]`` in dataset order."""
    from sklearn.preprocessing import LabelEncoder

    from models.gnn.gat.hyperparams import GatHyperParams
    from models.gnn.gat.train_gat import cached_dataset, graph_cache, prune_map

    hp = GatHyperParams(hyperparams_path)
    cache = graph_cache(hp, logger)
    prune = prune_map(hp) or {}
    encoder = LabelEncoder().fit(["anomaly", "white"])
    parts = {}
    for name in ("test", "valid", "train"):
        directory = getattr(hp.dataset, name)
        dataset = cached_dataset(hp, directory, encoder, logger, cache)
        tasks = []
        for key in dataset.keys:
            exclude = prune.get(key[0]) if len(key) > 3 else None
            tasks.append((os.path.join(directory, key[0] + ".gexf"), key[0], str(cache.path(key)),
                          cache.max_tx_fanout, cache.seed, exclude, key[1]))
        parts[name] = tasks
        logger.info("%s: %d graphs, %.1f GB, %d pruned", name, len(tasks), sum(t[6] for t in tasks) / 1e9,
                    sum(t[5] is not None for t in tasks))
    return parts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hyperparams", default="models/gnn/gine/hyperparams_v5_f3.json")
    parser.add_argument("--targets", default="/mnt/mydrive/validation-model/v7_chain_degree/targets.npy")
    parser.add_argument("--out", default="/mnt/mydrive/validation-model/v8_node_chain")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--chunk", type=int, default=10000)
    parser.add_argument("--large-bytes", type=int, default=200 << 20)
    parser.add_argument("--large-workers", type=int, default=4)
    parser.add_argument("--huge-bytes", type=int, default=2 << 30)
    parser.add_argument("--huge-workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="only the first N graphs of every part (for a trial run)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("node-chain")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    targets = np.load(args.targets, mmap_mode="r")
    parts = split_tasks(args.hyperparams, logger)
    started, done_bytes = time.time(), 0
    totals = {"graphs": 0, "failed": 0, "address_nodes": 0, "unknown_addresses": 0}
    for name, tasks in parts.items():
        if args.limit:
            tasks = tasks[:args.limit]
        for start in range(0, len(tasks), args.chunk):
            target_file = out / f"{name}_{start // args.chunk:03d}.npz"
            chunk = tasks[start:start + args.chunk]
            if target_file.exists():
                continue
            results = {}
            groups = (([t for t in chunk if t[6] < args.large_bytes], args.workers, 8),
                      ([t for t in chunk if args.large_bytes <= t[6] < args.huge_bytes], args.large_workers, 1),
                      ([t for t in chunk if t[6] >= args.huge_bytes], args.huge_workers, 1))
            for group, workers, chunksize in groups:
                if not group:
                    continue
                with ProcessPoolExecutor(max(1, workers), max_tasks_per_child=500) as pool:
                    for result in pool.map(_one, [t[:6] for t in group], chunksize=chunksize):
                        results[result[0]] = result[1:]
            stems = [t[1] for t in chunk]
            status = np.array([results[s][0] for s in stems], dtype=np.uint8)
            kind = np.concatenate([results[s][1] for s in stems])
            hashes = np.concatenate([results[s][2] for s in stems])
            offsets = np.concatenate([[0], np.cumsum([len(results[s][1]) for s in stems])]).astype(np.int64)
            position = np.minimum(np.searchsorted(targets, hashes), len(targets) - 1)
            found = (kind == ADDRESS) & (np.asarray(targets[position]) == hashes)
            index = np.where(found, position, -1).astype(np.int32)
            temporary = out / f"{target_file.stem}.tmp.npz"
            np.savez(temporary, stems=np.array(stems), offsets=offsets, status=status, kind=kind, index=index)
            os.replace(temporary, target_file)
            done_bytes += sum(t[6] for t in chunk)
            report = {"chunk": target_file.name, "graphs": len(chunk), "nodes": int(len(kind)),
                      "failed": int((status != OK).sum()), "address_nodes": int((kind == ADDRESS).sum()),
                      "unknown_addresses": int(((kind == ADDRESS) & ~found).sum()),
                      "gb": round(done_bytes / 1e9, 1), "minutes": round((time.time() - started) / 60, 1)}
            for key in totals:
                totals[key] += report[key]
            logger.info(json.dumps(report))
    logger.info("all done: %s", json.dumps(totals))


if __name__ == "__main__":
    main()

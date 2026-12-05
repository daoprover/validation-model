"""Compact tensor cache of the GEXF graphs, built once and reused by training and testing.

Parsing GEXF with networkx every epoch does not scale: the v2 dataset is
~475 GB of XML and its largest graphs need tens of GB of memory in networkx.
Each graph is streamed once (``xml.etree.ElementTree.iterparse``) into a small
record. A record holds the model node features exactly as
``GraphDatasetLoader`` computes them, the log-scaled edge values and the raw
edge timestamps; the edge time encoding, node typing and edge direction are
applied when a record is loaded, so they can change without a rebuild.

Records are keyed by the graph's file name, size and modification time.
Hard links (``split_dataset --link``) and ``copy2`` copies share all three,
so one cache serves every split built from the same graphs. Graph files are
never rewritten, so a key never goes stale; nothing is ever deleted here.

``max_tx_fanout`` bounds the few huge graphs (exchange batch payouts with
thousands of addresses in one transaction): a transaction node keeps at most
that many address neighbours (always including the labeled address), chosen
by a seeded RNG. Transaction and address node features still describe the
full transaction, so totals and counts are not lost. ``None`` keeps all.

A split can list transactions to prune from some graphs (``prune_transactions``,
written by ``dataset/split.py --strategy balanced``): a training graph that
shares transactions with validation or test graphs keeps everything except
those transaction nodes. Its record gets a fourth key part (a digest of the
pruned keys), is derived from the unpruned record, and its ``transactions``
meta no longer holds the pruned keys, so leakage checks see the pruned graph.
"""

import hashlib
import html
import json
import logging
import math
import os
import pickle
import random
import re
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from dataset.node_chain import NODE_CHAIN_COLUMNS, NodeChainStore
from utils.features import EDGE_TIME_FEATURES, edge_feature_dim, feature_vector, model_node_feature_vector
from utils.labels import binary_label

CACHE_FORMAT = 1
NODE_FEATURE_MODES = ("base", "typed", "typed_context", "typed_chain", "thesis_address")
# ``thesis_address`` (2024 GINE baseline, plan v1.1 C6/C7): the typed graph is projected on the fly to an
# address-only graph (one edge per input x output address pair of every transaction, at most
# ``THESIS_MAX_PAIRS_PER_TX`` per transaction, pairs with the labeled address always kept) with the
# thesis inputs: node [log1p(average fee), log1p(average amount), max time label], edge [amount, fee,
# time-label one-hot]. Existing modes are untouched (``materialize`` branches off before them).
THESIS_MAX_PAIRS_PER_TX = 100
THESIS_NODE_FEATURES = ("avg_fee_log", "avg_amount_log", "max_time_label")
THESIS_EDGE_VALUES = ("amount_log", "fee_log")
# Optional per-node context written by the deeper-graph pilot (index/pilot.py): whole-chain
# transaction count and lifetime of an address, hub flag (count over the pilot's limit),
# whether the stats are known, and the hop distance from the labeled address.
CONTEXT_KEYS = ("ctx_tx_count", "ctx_lifetime_blocks", "ctx_hub", "ctx_known", "hop")
EDGE_DIRECTIONS = ("forward", "both")
_INDEX_NAME = "index.pkl"


def _signed_log1p(value):
    return math.copysign(math.log1p(abs(value)), value)


def node_feature_dim(mode="base"):
    """``base``: the 5 log-scaled aggregates; ``typed`` adds is-transaction and is-labeled-address flags;
    ``typed_context`` adds the ``CONTEXT_KEYS`` columns (zeros for graphs without context);
    ``typed_chain`` adds the chain-wide statistics of every address node (``dataset/node_chain.py``)
    and a flag telling which nodes have them."""
    return {"base": 5, "typed": 7, "typed_context": 7 + len(CONTEXT_KEYS),
            "typed_chain": 7 + len(NODE_CHAIN_COLUMNS) + 1,
            "thesis_address": len(THESIS_NODE_FEATURES)}[mode]


def model_edge_dim(time_feature="time_of_day", direction="forward", node_features=None):
    """Edge feature width for a time encoding and edge direction (``both`` adds a reverse flag).

    ``node_features="thesis_address"`` has its own edge layout: amount, fee and the time-label one-hot."""
    if node_features == "thesis_address":
        if time_feature != "time_of_day":
            raise ValueError("thesis_address uses the time-of-day label; set edge_time_feature to time_of_day")
        return len(THESIS_EDGE_VALUES) + 4 + (1 if direction == "both" else 0)
    return edge_feature_dim(time_feature) + (1 if direction == "both" else 0)


def transaction_key(transaction_id):
    """64-bit key of a transaction node id, used for leakage checks (collisions ~1e-6 at 5M txs)."""
    return int.from_bytes(hashlib.blake2b(transaction_id.encode("utf-8"), digest_size=8).digest(), "big")


def parse_gexf(path):
    """Stream a GEXF file written by ``GraphHelper``.

    Returns ``label, node_ids, node_attrs, edges`` where ``node_attrs`` is a
    list of ``{title: value}`` and ``edges`` a list of
    ``(source_index, target_index, {title: value})`` in file order. Nodes
    referenced only by edges are added without attributes, as networkx does.
    """
    from xml.etree.ElementTree import iterparse

    attribute_titles = {"node": {}, "edge": {}}
    attribute_class = None
    label = None
    index = {}
    node_ids, node_attrs, edges = [], [], []

    def node_index(node_id):
        position = index.get(node_id)
        if position is None:
            position = index[node_id] = len(node_ids)
            node_ids.append(node_id)
            node_attrs.append({})
        return position

    for event, element in iterparse(path, events=("start", "end")):
        tag = element.tag.rpartition("}")[2]
        if event == "start":
            if tag == "graph":
                label = element.get("name")
            elif tag == "attributes":
                attribute_class = element.get("class")
            continue
        if tag == "attribute":
            attribute_titles.setdefault(attribute_class, {})[element.get("id")] = element.get("title")
        elif tag in ("node", "edge"):
            titles = attribute_titles["node" if tag == "node" else "edge"]
            values = {}
            for value in element.iter():
                if value.tag.rpartition("}")[2] == "attvalue":
                    values[titles.get(value.get("for"), value.get("for"))] = value.get("value")
            if tag == "node":
                position = node_index(element.get("id"))
                node_attrs[position] = values
            else:
                edges.append((node_index(element.get("source")), node_index(element.get("target")), values))
            element.clear()
    return label, node_ids, node_attrs, edges


def select_nodes(node_type, source, destination, target, address, max_tx_fanout=None, seed=42):
    """``(keep_edge, keep_node, sampled_transactions)`` of a parsed graph: which edges and nodes a record keeps.

    A transaction with more than ``max_tx_fanout`` address neighbours keeps a seeded sample of them
    (always the labeled address). Shared by ``build_record`` and by code that must name a record's
    nodes afterwards (``data/models/v8/node_chain_index.py``), so both select exactly the same nodes.
    """
    keep_edge = np.ones(len(source), dtype=bool)
    sampled_transactions = 0
    if max_tx_fanout and len(source):
        transaction_end = np.where(node_type[source] == 1, source, destination)
        address_end = np.where(node_type[source] == 1, destination, source)
        order = np.argsort(transaction_end, kind="stable")
        boundaries = np.flatnonzero(np.diff(transaction_end[order])) + 1
        rng = random.Random(f"{seed}:{address}")
        for group in np.split(order, boundaries):
            neighbours = sorted(set(address_end[group].tolist()))
            if len(neighbours) <= max_tx_fanout:
                continue
            sampled_transactions += 1
            others = [n for n in neighbours if n != target]
            chosen = set(rng.sample(others, max_tx_fanout - (1 if target in neighbours else 0)))
            if target in neighbours:
                chosen.add(target)
            keep_edge[group] = np.isin(address_end[group], list(chosen))

    keep_node = np.zeros(len(node_type), dtype=bool)
    keep_node[node_type == 1] = True
    keep_node[source[keep_edge]] = True
    keep_node[destination[keep_edge]] = True
    if target >= 0:
        keep_node[target] = True
    return keep_edge, keep_node, sampled_transactions


def build_record(path, address, max_tx_fanout=None, seed=42):
    """``(record, meta)`` for one graph file; ``record`` is what ``materialize`` turns into a ``Data``."""
    label, node_ids, node_attrs, edges = parse_gexf(path)
    if not node_ids:
        raise ValueError(f"Graph is empty: {path}")
    node_count = len(node_ids)
    node_type = np.array(
        [
            1 if str(attrs.get("node_type", "")).strip() in ("1", "1.0") or node_id.startswith("transaction:") else 0
            for node_id, attrs in zip(node_ids, node_attrs)
        ],
        dtype=np.uint8,
    )
    target_id = f"address:{address}"
    target = next((i for i, node_id in enumerate(node_ids) if node_id == target_id), -1)

    source = np.array([s for s, _, _ in edges], dtype=np.int64)
    destination = np.array([d for _, d, _ in edges], dtype=np.int64)
    edge_values = [feature_vector(attrs, ("amount", "fee", "size", "timestamp")) for _, _, attrs in edges]
    timestamps = np.array([values[3] for values in edge_values], dtype=np.float64)
    known = timestamps[timestamps > 0]
    reference_time = float(known.min()) if known.size else 0.0

    keep_edge, keep_node, sampled_transactions = select_nodes(node_type, source, destination, target, address,
                                                              max_tx_fanout, seed)
    new_index = np.cumsum(keep_node) - 1

    x = torch.tensor(
        np.array([model_node_feature_vector(node_attrs[i]) for i in np.flatnonzero(keep_node)], dtype=np.float64),
        dtype=torch.float,
    ).reshape(-1, 5)
    kept_edges = np.flatnonzero(keep_edge)
    record = {
        "format": CACHE_FORMAT,
        "label": label,
        "x": x,
        "node_type": torch.from_numpy(node_type[keep_node].copy()),
        "target": int(new_index[target]) if target >= 0 else -1,
        "edge_index": torch.from_numpy(
            np.stack([new_index[source[kept_edges]], new_index[destination[kept_edges]]]).astype(np.int64)
        ).reshape(2, -1),
        "edge_values": torch.tensor(
            np.array([[_signed_log1p(v) for v in edge_values[i][:3]] for i in kept_edges], dtype=np.float64),
            dtype=torch.float,
        ).reshape(-1, 3),
        "timestamp": torch.from_numpy(timestamps[kept_edges].copy()),
        "reference_time": reference_time,
    }
    kept_nodes = np.flatnonzero(keep_node)
    if any(key in node_attrs[i] for i in kept_nodes for key in CONTEXT_KEYS):
        record["context"] = torch.tensor(
            np.array([_context_vector(node_attrs[i]) for i in kept_nodes], dtype=np.float64), dtype=torch.float,
        ).reshape(-1, len(CONTEXT_KEYS))
    meta = {
        "label": label,
        "num_nodes": int(keep_node.sum()),
        "num_edges": int(len(kept_edges)),
        "full_nodes": node_count,
        "full_edges": len(edges),
        "sampled_transactions": sampled_transactions,
        "has_target": target >= 0,
        "transactions": np.array(
            sorted(transaction_key(node_ids[i]) for i in np.flatnonzero(node_type == 1)), dtype=np.uint64
        ),
    }
    return record, meta


def _time_features(timestamp, reference_time, time_feature):
    """Torch twin of ``utils.features.model_edge_feature_vectors`` time columns."""
    known = timestamp > 0
    columns = []
    if time_feature in ("relative", "both"):
        elapsed = torch.where(
            known & (reference_time > 0), (timestamp - reference_time).clamp(min=0), torch.zeros_like(timestamp)
        )
        columns.append(torch.log1p(elapsed).unsqueeze(1))
    if time_feature in ("time_of_day", "both"):
        hour = torch.floor(torch.remainder(timestamp, 86400) / 3600)
        bucket = torch.full_like(hour, 3, dtype=torch.long)
        bucket[(hour >= 6) & (hour < 12)] = 0
        bucket[(hour >= 12) & (hour < 18)] = 1
        bucket[(hour >= 18) & (hour < 24)] = 2
        one_hot = torch.nn.functional.one_hot(bucket, 4).to(torch.float64)
        one_hot[~known] = 0
        columns.append(one_hot)
    return torch.cat(columns, dim=1).to(torch.float)


def _context_vector(attrs):
    values = feature_vector(attrs, CONTEXT_KEYS)
    return [math.log1p(max(values[0], 0.0)), math.log1p(max(values[1], 0.0))] + values[2:]


def _time_bucket(timestamp):
    """Time label 0-3 of ``timestamp`` (paper Eq. 1; ``utils.features.timestamp_bucket``), -1 if unknown."""
    hour = torch.floor(torch.remainder(timestamp, 86400) / 3600)
    bucket = torch.full(hour.shape, 3, dtype=torch.long)
    bucket[(hour >= 6) & (hour < 12)] = 0
    bucket[(hour >= 12) & (hour < 18)] = 1
    bucket[(hour >= 18) & (hour < 24)] = 2
    bucket[~(timestamp > 0)] = -1
    return bucket


def project_address_graph(record, max_pairs_per_tx=THESIS_MAX_PAIRS_PER_TX, seed=42, graph_id=""):
    """Address-only projection of a typed record (2024 thesis graph, without the 2024 bugs).

    Every transaction ``t`` links each of its input addresses (edges address -> t) to each of its output
    addresses (edges t -> address), one directed edge per (t, input, output); repeated pairs from different
    transactions stay separate edges (the 2024 ``DiGraph`` kept only the last one). A transaction with more
    than ``max_pairs_per_tx`` pairs keeps every pair that contains the labeled address plus a seeded sample
    (``seed``, ``graph_id``, transaction position) of the others, up to ``max_pairs_per_tx`` in total
    (target pairs are kept even beyond it). Returns ``(source, destination, out_edge)`` as int64 arrays over
    the record's node ids; ``out_edge`` is the index of the record edge t -> output (amount, timestamp).
    """
    node_type = record["node_type"].numpy()
    src, dst = record["edge_index"].numpy()
    target = int(record["target"])
    is_input = (node_type[src] == 0) & (node_type[dst] == 1)
    is_output = (node_type[src] == 1) & (node_type[dst] == 0)
    in_tx, in_addr = dst[is_input], src[is_input]
    out_edges = np.flatnonzero(is_output)
    out_tx, out_addr = src[out_edges], dst[out_edges]
    sources, destinations, carried = [], [], []
    if len(in_tx) and len(out_tx):
        in_order = np.argsort(in_tx, kind="stable")
        out_order = np.argsort(out_tx, kind="stable")
        in_tx_sorted, out_tx_sorted = in_tx[in_order], out_tx[out_order]
        for position, tx in enumerate(np.intersect1d(in_tx_sorted, out_tx_sorted)):
            lo, hi = np.searchsorted(in_tx_sorted, tx), np.searchsorted(in_tx_sorted, tx, side="right")
            inputs = in_addr[in_order[lo:hi]]
            lo, hi = np.searchsorted(out_tx_sorted, tx), np.searchsorted(out_tx_sorted, tx, side="right")
            outputs = out_order[lo:hi]  # positions in out_edges
            pair_in = np.repeat(inputs, len(outputs))
            pair_out = np.tile(outputs, len(inputs))
            if max_pairs_per_tx and len(pair_in) > max_pairs_per_tx:
                with_target = (pair_in == target) | (out_addr[pair_out] == target)
                keep = np.flatnonzero(with_target)
                others = np.flatnonzero(~with_target)
                room = max(max_pairs_per_tx - len(keep), 0)
                if room and len(others):
                    rng = np.random.default_rng(
                        int.from_bytes(hashlib.blake2b(f"{seed}:{graph_id}:{int(tx)}".encode(), digest_size=8)
                                       .digest(), "big"))
                    keep = np.concatenate([keep, rng.choice(others, size=min(room, len(others)), replace=False)])
                keep.sort()
                pair_in, pair_out = pair_in[keep], pair_out[keep]
            sources.append(pair_in)
            destinations.append(out_addr[pair_out])
            carried.append(out_edges[pair_out])
    if not sources:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    return (np.concatenate(sources).astype(np.int64), np.concatenate(destinations).astype(np.int64),
            np.concatenate(carried).astype(np.int64))


def thesis_node_features(record):
    """``[nodes, 3]`` thesis node inputs of every record node, from the typed graph's aggregates.

    average fee = total fees / transactions, average amount = ``avg_transaction_value`` (the cached
    ``x[:, 3]``, ``x[:, 2]`` and ``x[:, 4]`` are signed log1p values and are inverted exactly), both as log1p;
    max time label = largest time label (0-3) of the node's edges with a known timestamp, 0 if none."""
    x = record["x"].to(torch.float64)
    fees = torch.expm1(x[:, 3].abs()) * torch.sign(x[:, 3])
    count = torch.expm1(x[:, 2].abs()).clamp(min=1.0)
    avg_fee = torch.log1p((fees / count).clamp(min=0.0))
    avg_amount = x[:, 4]
    bucket = _time_bucket(record["timestamp"])
    src, dst = record["edge_index"]
    node_count = x.size(0)
    max_label = torch.full((node_count,), -1, dtype=torch.long)
    if bucket.numel():
        max_label = max_label.scatter_reduce(0, src, bucket, reduce="amax")
        max_label = max_label.scatter_reduce(0, dst, bucket, reduce="amax")
    max_label = max_label.clamp(min=0).to(torch.float64)
    return torch.stack([avg_fee, avg_amount, max_label], dim=1).to(torch.float)


def materialize_thesis(record, encoded_label, edge_direction="forward", max_pairs_per_tx=THESIS_MAX_PAIRS_PER_TX,
                       seed=42, graph_id=""):
    """``Data`` of the 2024 thesis input: address-only projection (``project_address_graph``) with thesis node
    and edge features. Nodes: address nodes in at least one kept pair, plus the labeled address."""
    source, destination, carried = project_address_graph(record, max_pairs_per_tx, seed, graph_id)
    node_type = record["node_type"].numpy()
    target = int(record["target"])
    keep = np.zeros(len(node_type), dtype=bool)
    keep[source] = True
    keep[destination] = True
    if target >= 0:
        keep[target] = True
    keep &= node_type == 0
    new_index = np.cumsum(keep) - 1
    x = thesis_node_features(record)[torch.from_numpy(np.flatnonzero(keep))]
    node_count = int(keep.sum())
    target_mask = torch.zeros(node_count, dtype=torch.bool)
    if target >= 0:
        target_mask[int(new_index[target])] = True
    edge_index = torch.from_numpy(np.stack([new_index[source], new_index[destination]]).astype(np.int64)).reshape(2, -1)
    carried_t = torch.from_numpy(carried)
    tx_of_edge = record["edge_index"][0][carried_t]  # the transaction node of each pair (edge t -> output)
    amount = record["edge_values"][carried_t, 0:1]
    fee = record["x"][tx_of_edge, 3:4]  # signed log1p of the transaction fee
    bucket = _time_bucket(record["timestamp"][carried_t])
    one_hot = torch.nn.functional.one_hot(bucket.clamp(min=0), 4).to(torch.float)
    one_hot[bucket < 0] = 0
    edge_attr = torch.cat([amount.to(torch.float), fee.to(torch.float), one_hot], dim=1).reshape(-1, 6)
    if edge_direction == "both":
        forward = torch.cat([edge_attr, torch.zeros(edge_attr.size(0), 1)], dim=1)
        backward = torch.cat([edge_attr, torch.ones(edge_attr.size(0), 1)], dim=1)
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        edge_attr = torch.cat([forward, backward], dim=0)
    elif edge_direction != "forward":
        raise ValueError(f"edge_direction must be one of {EDGE_DIRECTIONS}, got {edge_direction!r}")
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=torch.tensor([encoded_label], dtype=torch.long),
                target_mask=target_mask, num_nodes=node_count)


def materialize(record, encoded_label, time_feature="time_of_day", node_features="base", edge_direction="forward",
                node_chain=None):
    """Model input ``Data`` of a cached record; ``node_chain`` holds the record's rows of the node chain
    table (``[nodes, len(NODE_CHAIN_COLUMNS)]``) and is required by ``node_features="typed_chain"``."""
    if time_feature not in EDGE_TIME_FEATURES:
        raise ValueError(f"time_feature must be one of {EDGE_TIME_FEATURES}, got {time_feature!r}")
    x = record["x"]
    node_count = x.size(0)
    target_mask = torch.zeros(node_count, dtype=torch.bool)
    if record["target"] >= 0:
        target_mask[record["target"]] = True
    if node_features in ("typed", "typed_context", "typed_chain"):
        x = torch.cat([x, (record["node_type"] == 1).float().unsqueeze(1), target_mask.float().unsqueeze(1)], dim=1)
        if node_features == "typed_context":
            context = record.get("context")
            x = torch.cat([x, context if context is not None else torch.zeros(node_count, len(CONTEXT_KEYS))], dim=1)
        elif node_features == "typed_chain":
            if node_chain is None or tuple(node_chain.shape) != (node_count, len(NODE_CHAIN_COLUMNS)):
                shape = None if node_chain is None else tuple(node_chain.shape)
                raise ValueError(f"typed_chain needs node_chain of shape {(node_count, len(NODE_CHAIN_COLUMNS))}, "
                                 f"got {shape}")
            # Statistics exist for address nodes other than the labeled address; all other rows are zero.
            known = ((record["node_type"] == 0) & ~target_mask).float().unsqueeze(1)
            x = torch.cat([x, node_chain.to(x.dtype) * known, known], dim=1)
    elif node_features == "thesis_address":
        return materialize_thesis(record, encoded_label, edge_direction)
    elif node_features != "base":
        raise ValueError(f"node_features must be one of {NODE_FEATURE_MODES}, got {node_features!r}")

    edge_index = record["edge_index"]
    edge_attr = torch.cat(
        [record["edge_values"], _time_features(record["timestamp"], record["reference_time"], time_feature)], dim=1
    )
    if edge_direction == "both":
        forward = torch.cat([edge_attr, torch.zeros(edge_attr.size(0), 1)], dim=1)
        backward = torch.cat([edge_attr, torch.ones(edge_attr.size(0), 1)], dim=1)
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        edge_attr = torch.cat([forward, backward], dim=0)
    elif edge_direction != "forward":
        raise ValueError(f"edge_direction must be one of {EDGE_DIRECTIONS}, got {edge_direction!r}")
    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor([encoded_label], dtype=torch.long),
        target_mask=target_mask,
        num_nodes=node_count,
    )


def graph_key(path):
    """``(address, size, mtime_ns)``: shared by hard links and ``copy2`` copies of a graph file."""
    stat = os.stat(path)
    return Path(path).stem, stat.st_size, stat.st_mtime_ns


def record_name(key):
    address, size, mtime_ns = key[:3]
    suffix = f"-p{key[3]}" if len(key) > 3 else ""
    return f"{address}-{size:x}-{mtime_ns:x}{suffix}.pt"


def prune_digest(keys):
    """Short digest of a set of 64-bit transaction keys (the fourth part of a pruned record's key)."""
    data = np.unique(np.asarray(list(keys), dtype=np.uint64)).tobytes()
    return hashlib.blake2b(data, digest_size=8).hexdigest()


def load_prune_map(path):
    """``{graph file stem: uint64 array of transaction keys to prune}`` from a split's ``prune.pkl``."""
    with open(path, "rb") as handle:
        return pickle.load(handle)


_TRANSACTION_NODE_LINE = re.compile(rb'<node id="(transaction:[^"]*)"')


def transaction_node_keys(path):
    """Keys of the transaction nodes of a GEXF file in file order (reads only the ``<nodes>`` part)."""
    keys = []
    with open(path, "rb") as handle:
        for line in handle:
            if b"<edges" in line:
                break
            match = _TRANSACTION_NODE_LINE.search(line)
            if match:
                keys.append(transaction_key(html.unescape(match.group(1).decode("utf-8"))))
    return keys


def prune_masks(node_type, source, destination, target, node_keys, exclude):
    """``(keep_edge, keep_node)`` of a record after removing the transaction nodes whose keys are in ``exclude``."""
    transaction_positions = np.flatnonzero(node_type == 1)
    if len(transaction_positions) != len(node_keys):
        raise ValueError(f"{len(node_keys)} transaction ids for {len(transaction_positions)} transaction nodes")
    removed = np.zeros(len(node_type), dtype=bool)
    removed[transaction_positions[[int(k) in exclude for k in node_keys]]] = True
    keep_edge = ~(removed[source] | removed[destination])
    keep_node = (node_type == 1) & ~removed
    keep_node[source[keep_edge]] = True
    keep_node[destination[keep_edge]] = True
    if target >= 0:
        keep_node[target] = True
    return keep_edge, keep_node


def prune_record(record, meta, node_keys, exclude):
    """``(record, meta)`` without the transaction nodes whose keys are in ``exclude``.

    ``node_keys`` are the record's transaction node keys in node order. Edges
    of removed transactions go too, and so do address nodes left without
    edges (never the labeled address).
    """
    exclude = set(int(k) for k in exclude)
    source, destination = record["edge_index"].numpy()
    target = int(record["target"])
    keep_edge, keep_node = prune_masks(record["node_type"].numpy(), source, destination, target, node_keys, exclude)
    new_index = np.cumsum(keep_node) - 1
    timestamps = record["timestamp"][torch.from_numpy(keep_edge)]
    known = timestamps[timestamps > 0]
    pruned = dict(record)
    pruned.update({
        "x": record["x"][torch.from_numpy(keep_node)],
        "node_type": record["node_type"][torch.from_numpy(keep_node)],
        "target": int(new_index[target]) if target >= 0 else -1,
        "edge_index": torch.from_numpy(
            np.stack([new_index[source[keep_edge]], new_index[destination[keep_edge]]]).astype(np.int64)
        ).reshape(2, -1),
        "edge_values": record["edge_values"][torch.from_numpy(keep_edge)],
        "timestamp": timestamps,
        "reference_time": float(known.min()) if len(known) else record["reference_time"],
    })
    if "context" in record:
        pruned["context"] = record["context"][torch.from_numpy(keep_node)]
    kept_keys = np.array(sorted(set(int(k) for k in node_keys) - exclude), dtype=np.uint64)
    pruned_meta = dict(meta)
    pruned_meta.update({
        "num_nodes": int(keep_node.sum()),
        "num_edges": int(keep_edge.sum()),
        "transactions": kept_keys,
        "pruned_transactions": len(set(int(k) for k in node_keys) & exclude),
    })
    return pruned, pruned_meta


def _build_one(task):
    path, key, cache_dir, max_tx_fanout, seed = task
    target = Path(cache_dir) / record_name(key)
    try:
        record, meta = build_record(path, key[0], max_tx_fanout, seed)
    except Exception as exc:  # noqa: BLE001 - reported per graph; the build continues
        return key, None, f"{type(exc).__name__}: {exc}"[:300]
    temporary = target.with_suffix(".pt.tmp")
    torch.save(record, temporary)
    os.replace(temporary, target)
    return key, meta, None


def _build_pruned(task):
    path, key, base_path, base_meta, cache_dir, max_tx_fanout, seed, exclude = task
    target = Path(cache_dir) / record_name(key)
    try:
        if base_meta is not None and os.path.exists(base_path):
            record, meta = torch.load(base_path, weights_only=True), base_meta
        else:
            record, meta = build_record(path, key[0], max_tx_fanout, seed)
        record, meta = prune_record(record, meta, transaction_node_keys(path), exclude)
    except Exception as exc:  # noqa: BLE001 - reported per graph; the build continues
        return key, None, f"{type(exc).__name__}: {exc}"[:300]
    temporary = target.with_suffix(".pt.tmp")
    torch.save(record, temporary)
    os.replace(temporary, target)
    return key, meta, None


class GraphCache:
    """On-disk record store with an index of per-graph metadata."""

    def __init__(self, root, max_tx_fanout=None, seed=42, logger=None):
        tag = f"fanout{max_tx_fanout}" if max_tx_fanout else "full"
        self.dir = Path(root) / f"v{CACHE_FORMAT}_{tag}_seed{seed}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_tx_fanout = max_tx_fanout
        self.seed = seed
        self.logger = logger or logging.getLogger(__name__)
        self.index_path = self.dir / _INDEX_NAME
        self.index = {}
        if self.index_path.exists():
            with open(self.index_path, "rb") as handle:
                self.index = pickle.load(handle)
        (self.dir / "config.json").write_text(json.dumps(
            {"format": CACHE_FORMAT, "max_tx_fanout": max_tx_fanout, "seed": seed}, indent=2))

    def _save_index(self):
        temporary = self.index_path.with_suffix(".tmp")
        with open(temporary, "wb") as handle:
            pickle.dump(self.index, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, self.index_path)

    def path(self, key):
        return self.dir / record_name(key)

    def ensure(self, paths, workers=4, large_bytes=100 << 20, large_workers=3, prune=None):
        """Build missing records for ``paths``; returns their keys (failed graphs are logged and skipped).

        ``prune`` (``{file stem: transaction keys}``) gives the listed graphs pruned records.
        """
        keys = {path: graph_key(path) for path in paths}
        pruned = {}
        if prune:
            for path, key in keys.items():
                exclude = prune.get(key[0])
                if exclude is not None and len(exclude):
                    pruned[path] = (key, exclude)
                    keys[path] = key + (prune_digest(exclude),)
        missing = [path for path, key in keys.items() if key not in self.index or not self.path(key).exists()]
        # Unpruned records first: pruned ones are derived from them.
        base_missing = [path for path, (key, _) in pruned.items()
                        if path in missing and (key not in self.index or not self.path(key).exists())]
        if base_missing:
            self.logger.info("Graph cache %s: %s unpruned records to build first", self.dir, len(base_missing))
            self.ensure(base_missing, workers, large_bytes, large_workers)
        pruned_missing = [path for path in missing if path in pruned]
        if pruned_missing:
            self._build_pruned(pruned_missing, keys, pruned, workers)
        missing = [path for path in missing if path not in pruned]
        if missing:
            self.logger.info("Graph cache %s: %s of %s graphs to build", self.dir, len(missing), len(keys))
            sizes = {path: keys[path][1] for path in missing}
            small = sorted((p for p in missing if sizes[p] < large_bytes), key=sizes.get)
            large = sorted((p for p in missing if sizes[p] >= large_bytes), key=sizes.get)
            failures = {}
            started, done, built_bytes = time.time(), 0, 0
            total_bytes = sum(sizes.values())
            for group, group_workers in ((small, workers), (large, large_workers)):
                if not group:
                    continue
                tasks = [(str(p), keys[p], str(self.dir), self.max_tx_fanout, self.seed) for p in group]
                with ProcessPoolExecutor(max_workers=max(1, group_workers), max_tasks_per_child=200) as pool:
                    for key, meta, error in pool.map(_build_one, tasks, chunksize=1 if group is large else 16):
                        done += 1
                        built_bytes += key[1]
                        if error:
                            failures[key[0]] = error
                        else:
                            self.index[key] = meta
                        if done % 2000 == 0 or key[1] >= large_bytes:
                            elapsed = time.time() - started
                            self.logger.info(
                                "cache: %s/%s graphs, %.1f/%.1f GB, %.0f MB/s, %s failed",
                                done, len(missing), built_bytes / 1e9, total_bytes / 1e9,
                                built_bytes / 1e6 / max(elapsed, 1e-9), len(failures))
                        if done % 5000 == 0:
                            self._save_index()
            self._save_index()
            if failures:
                with open(self.dir / "failures.jsonl", "a") as handle:
                    for address, error in sorted(failures.items()):
                        handle.write(json.dumps({"address": address, "error": error}) + "\n")
                self.logger.warning("Graph cache: %s graphs failed (see %s)", len(failures), self.dir / "failures.jsonl")
        return [key for key in keys.values() if key in self.index]

    def _build_pruned(self, paths, keys, pruned, workers):
        self.logger.info("Graph cache %s: %s pruned records to build", self.dir, len(paths))
        tasks = []
        for path in paths:
            base_key, exclude = pruned[path]
            tasks.append((str(path), keys[path], str(self.path(base_key)), self.index.get(base_key), str(self.dir),
                          self.max_tx_fanout, self.seed, np.asarray(exclude, dtype=np.uint64)))
        failures, done, started = {}, 0, time.time()
        with ProcessPoolExecutor(max_workers=max(1, workers), max_tasks_per_child=200) as pool:
            for key, meta, error in pool.map(_build_pruned, tasks, chunksize=4):
                done += 1
                if error:
                    failures[key[0]] = error
                else:
                    self.index[key] = meta
                if done % 2000 == 0:
                    self.logger.info("cache: %s/%s pruned records, %.0f s, %s failed", done, len(tasks),
                                     time.time() - started, len(failures))
                if done % 5000 == 0:
                    self._save_index()
        self._save_index()
        if failures:
            with open(self.dir / "failures.jsonl", "a") as handle:
                for address, error in sorted(failures.items()):
                    handle.write(json.dumps({"address": address, "error": error, "pruned": True}) + "\n")
            self.logger.warning("Graph cache: %s pruned records failed (see %s)", len(failures),
                                self.dir / "failures.jsonl")

    def load(self, key):
        return torch.load(self.path(key), weights_only=True)


def list_graphs(directory):
    if not os.path.isdir(directory):
        raise ValueError(f"Graph dataset directory does not exist: {directory}")
    return [os.path.join(directory, name) for name in sorted(os.listdir(directory)) if name.endswith(".gexf")]


class CachedGraphDataset(torch.utils.data.Dataset):
    """Dataset over cached records of the ``.gexf`` graphs in ``base_dir``."""

    def __init__(self, base_dir, label_encoder, cache, logger=None, time_feature="time_of_day",
                 node_features="base", edge_direction="forward", workers=4, preload=False, prune=None,
                 graph_features=False, node_chain_table=None,
                 thesis_max_pairs=THESIS_MAX_PAIRS_PER_TX, projection_seed=42):
        """``thesis_max_pairs`` / ``projection_seed``: pair cap and sampling seed of
        ``node_features="thesis_address"``. Node-table transforms (placement control) are part of
        ``node_chain_table`` (``dataset/node_chain.py``)."""
        if node_features not in NODE_FEATURE_MODES:
            raise ValueError(f"node_features must be one of {NODE_FEATURE_MODES}, got {node_features!r}")
        self.thesis_max_pairs = thesis_max_pairs
        self.projection_seed = projection_seed
        self.base_dir = base_dir
        self.cache = cache
        self.time_feature = time_feature
        self.node_features = node_features
        self.edge_direction = edge_direction
        self.label_encoder = label_encoder
        self.graph_features = graph_features
        self.logger = logger or logging.getLogger(__name__)
        self.keys = cache.ensure(list_graphs(base_dir), workers=workers, prune=prune)
        self.meta = [cache.index[key] for key in self.keys]
        # Raw labels keep the family (``princetonCerber``); ``labels`` are binary (anomaly / white).
        self.raw_labels = [meta["label"] for meta in self.meta]
        self.labels = [binary_label(meta["label"], key[0]) for key, meta in zip(self.keys, self.meta)]
        self.encoded = [int(v) for v in label_encoder.transform(self.labels)] if self.labels else []
        self.num_nodes = [meta["num_nodes"] for meta in self.meta]
        # Optional per-graph training weights (``data.sample_weight``), e.g. family balancing.
        self.sample_weights = None
        # Chain feature sets (v4, v4a) extend the v3 graph features with columns read from a table.
        self.chain_features = None
        if graph_features and graph_features is not True:
            from models.tabular.features import CHAIN_TABLES, chain_feature_tensor

            if graph_features in CHAIN_TABLES:
                self.chain_features = chain_feature_tensor(base_dir, graph_features, [key[0] for key in self.keys])
        # Node feature mode ``typed_chain`` reads per-node chain statistics from a table of the split.
        # ``node_chain_table`` names another table of the same layout (default: statistics to the chain tip).
        self.node_chain = (NodeChainStore(base_dir, [key[0] for key in self.keys], table=node_chain_table)
                           if node_features == "typed_chain" else None)
        self.records = None
        if preload:
            self.records = [cache.load(key) for key in self.keys]

    def __len__(self):
        return len(self.keys)

    def __getstate__(self):
        # DataLoader workers (spawned) need only the record paths, labels and options,
        # not the cache index with every graph's transaction keys.
        state = dict(self.__dict__)
        state["record_paths"] = [self.cache.path(key) for key in self.keys]
        state["cache"] = None
        state["meta"] = None
        return state

    def transaction_sets(self):
        return [set(meta["transactions"].tolist()) for meta in self.meta]

    def __getitem__(self, idx):
        if self.records is not None:
            record = self.records[idx]
        elif self.cache is not None:
            record = self.cache.load(self.keys[idx])
        else:
            record = torch.load(self.record_paths[idx], weights_only=True)
        if self.node_features == "thesis_address":
            data = materialize_thesis(record, self.encoded[idx], self.edge_direction, self.thesis_max_pairs,
                                      self.projection_seed, self.keys[idx][0])
        else:
            data = materialize(record, self.encoded[idx], self.time_feature, self.node_features, self.edge_direction,
                               node_chain=self.node_chain.rows(idx) if self.node_chain is not None else None)
        if self.graph_features:  # the tabular features of the graph (``models.tabular.features``)
            from models.tabular.features import graph_feature_tensor

            if self.chain_features is not None:
                data.graph_features = torch.cat([graph_feature_tensor(record, "v3"),
                                                 self.chain_features[idx:idx + 1]], dim=1)
            else:
                data.graph_features = graph_feature_tensor(record, "v1" if self.graph_features is True
                                                           else self.graph_features)
        if self.sample_weights is not None:
            data.sample_weight = torch.tensor([self.sample_weights[idx]], dtype=torch.float)
        return data


class NodeBudgetBatchSampler(torch.utils.data.Sampler):
    """Batches of at most ``batch_size`` graphs and ``max_nodes`` nodes (a bigger graph goes alone).

    Shuffled per epoch from ``seed`` and ``set_epoch``, so runs and resumes are reproducible.
    """

    def __init__(self, num_nodes, batch_size, max_nodes=None, shuffle=True, seed=42):
        self.num_nodes = list(num_nodes)
        self.batch_size = batch_size
        self.max_nodes = max_nodes
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _batches(self):
        order = list(range(len(self.num_nodes)))
        if self.shuffle:
            random.Random(zlib.crc32(f"{self.seed}:{self.epoch}".encode())).shuffle(order)
        batch, nodes = [], 0
        for index in order:
            size = self.num_nodes[index]
            if batch and (len(batch) >= self.batch_size or (self.max_nodes and nodes + size > self.max_nodes)):
                yield batch
                batch, nodes = [], 0
            batch.append(index)
            nodes += size
        if batch:
            yield batch

    def __iter__(self):
        return iter(list(self._batches()))

    def __len__(self):
        return sum(1 for _ in self._batches())

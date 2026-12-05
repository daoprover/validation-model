"""Node chain table as of each graph's own time (no-future-data check of node_features typed_chain).

node_chain_v1.npy counts every address up to block 975359, long after most graphs end. For a graph
whose last transaction is at height h, the statistics of an address with tx transactions between
its first and last block are approximated as in data/models/v7/ablation_chain_asof.py, assuming
uniform activity over its lifetime:

    share      = clip((h - first + 1) / (last - first + 1), 0, 1)
    tx as of h = max(tx * share, 1)                    (it transacted with the graph at least once)
    lifetime   = clip(h - first + 1, 1, last - first + 1)
    logd = log1p(tx as of h), loglife = log(lifetime), lograte = log(tx as of h / lifetime)
    recv_share: unchanged (the approximation has nothing better)

The graph's height comes from its last transaction time (``year_last`` of the tabular features) and
the block header times (v7_chain_span/block_times.npy). Graphs without a known time keep the tip values.
Output: <out>/node_chain_asof_v1.npy and node_chain_asof_v1_index.npz (same node order as
node_chain_v1.npy); never overwritten.
"""
import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, ".")
sys.path.insert(0, "data/models/v7")
sys.path.insert(0, "data/models/v8")
from ablation_chain_asof import END, block_times, year_to_unix
from build_node_chain_features import chunk_files
from dataset.node_chain import NODE_CHAIN_COLUMNS, node_chain_index_name
from models.gnn.gat.hyperparams import GatHyperParams
from models.gnn.gat.train_gat import cached_dataset, graph_cache
from models.tabular.features import feature_table, to_matrix

TABLE = "node_chain_asof_v1.npy"


def asof_features(index, height, tx, recv, first, last):
    """``[len(index), 4]`` float32; ``height``: the graph height of every node (NaN -> chain tip)."""
    known = index >= 0
    k = np.where(known, index, 0)
    d = np.asarray(tx[k], dtype=np.float64)
    f = np.asarray(first[k], dtype=np.float64)
    life = np.asarray(last[k], dtype=np.float64) - f + 1.0
    h = np.where(np.isnan(height), float(END), height)
    age = h - f + 1.0
    d_asof = np.maximum(d * np.clip(age / np.maximum(life, 1.0), 0.0, 1.0), 1.0)
    life_asof = np.clip(age, 1.0, np.maximum(life, 1.0))
    out = np.zeros((len(index), len(NODE_CHAIN_COLUMNS)), dtype=np.float32)
    out[:, 0] = np.log1p(d_asof)
    out[:, 1] = np.log(d_asof / life_asof)
    out[:, 2] = np.log(life_asof)
    out[:, 3] = np.asarray(recv[k], dtype=np.float64) / np.maximum(d, 1.0)
    out[~known] = 0.0
    return out


def graph_heights(logger):
    """stem -> height of the graph's last transaction (NaN when its time is unknown)."""
    hp = GatHyperParams("models/tabular/hyperparams_v5_f3.json")
    encoder = LabelEncoder().fit(["anomaly", "white"])
    cache = graph_cache(hp, logger)
    times = np.maximum.accumulate(block_times(logger))  # header times are not strictly increasing
    heights = {}
    for split in ("train", "valid", "test"):
        data = cached_dataset(hp, getattr(hp.dataset, split), encoder, logger, cache)
        x, columns = to_matrix(feature_table(data, logger=logger, feature_set="v3"), True, "v3")
        unix = year_to_unix(x[:, columns.index("year_last")])
        height = np.searchsorted(times, unix, side="right") - 1.0
        height[np.isnan(unix)] = np.nan
        heights.update(zip([key[0] for key in data.keys], height.tolist()))
    return heights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="/mnt/mydrive/validation-model/v8_node_chain")
    parser.add_argument("--degree", default="/mnt/mydrive/validation-model/v7_chain_degree/degree.npz")
    parser.add_argument("--span", default="/mnt/mydrive/validation-model/v7_chain_span/span.npz")
    parser.add_argument("--out", default="/mnt/mydrive/validation-model/v2/split_v4/chain_features")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("node-chain-asof")
    out = Path(args.out)
    table_path, index_path = out / TABLE, out / node_chain_index_name(TABLE)
    if table_path.exists() or index_path.exists():
        raise FileExistsError(f"{table_path} or {index_path} exists; node chain tables are never overwritten")
    heights = graph_heights(logger)
    logger.info("graph heights: %d known of %d", sum(not np.isnan(v) for v in heights.values()), len(heights))
    files = chunk_files(args.index)
    nodes = sum(int(np.load(f)["offsets"][-1]) for f in files)
    degree, span = np.load(args.degree), np.load(args.span)
    tx, recv, first, last = degree["tx"], degree["recv"], span["first"], span["last"]
    temporary = out / (TABLE + ".tmp")
    table = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16, shape=(nodes, len(NODE_CHAIN_COLUMNS)))
    stems, offsets, position, known_nodes, before_first = [], [0], 0, 0, 0
    sums = np.zeros(len(NODE_CHAIN_COLUMNS))
    for path in files:
        z = np.load(path)
        index, chunk_stems = z["index"], z["stems"].tolist()
        missing = [s for s in chunk_stems if s not in heights]
        if missing:
            raise KeyError(f"{len(missing)} graphs of {path} (e.g. {missing[0]}) have no feature row")
        height = np.repeat(np.array([heights[s] for s in chunk_stems]), np.diff(z["offsets"]))
        values = asof_features(index, height, tx, recv, first, last)
        table[position:position + len(index)] = values.astype(np.float16)
        known = index >= 0
        before_first += int((known & (np.nan_to_num(height, nan=float(END)) < first[np.where(known, index, 0)])).sum())
        stems.extend(chunk_stems)
        offsets.extend((z["offsets"][1:] + position).tolist())
        position += len(index)
        known_nodes += int(known.sum())
        sums += values[known].sum(axis=0, dtype=np.float64)
        logger.info("%s: %d graphs, %d nodes", os.path.basename(path), len(chunk_stems), len(index))
    table.flush()
    del table
    os.replace(temporary, table_path)
    temporary_index = out / ("tmp_" + node_chain_index_name(TABLE))
    np.savez(temporary_index, stems=np.array(stems), offsets=np.array(offsets, dtype=np.int64),
             columns=np.array(NODE_CHAIN_COLUMNS))
    os.replace(temporary_index, index_path)
    logger.info("wrote %s: %d graphs, %d nodes, %d with statistics, %d of them first seen after the graph's "
                "height (time resolution)", table_path, len(stems), nodes, known_nodes, before_first)
    logger.info("column means over nodes with statistics: %s",
                dict(zip(NODE_CHAIN_COLUMNS, np.round(sums / max(known_nodes, 1), 3).tolist())))


if __name__ == "__main__":
    main()

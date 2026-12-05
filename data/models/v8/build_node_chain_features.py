"""Write the per-node chain table of split_v4 (node feature mode ``typed_chain``, dataset/node_chain.py).

Inputs:
  v8_node_chain/{test,valid,train}_NNN.npz  node -> row of the chain tables (node_chain_index.py)
  v7_chain_degree/degree.npz                tx, recv per address (chain_degree.py)
  v7_chain_span/span.npz                    first, last block per address (chain_span.py)
Output in <split root>/chain_features/ (never overwritten):
  node_chain_v1.npy        float16 [all nodes, 4]: logd, lograte, loglife, recv_share
  node_chain_v1_index.npz  stems, offsets (node range per graph), status (0 = verified against the cache)
Usage: python data/models/v8/build_node_chain_features.py [--graphs 351501]
"""
import argparse
import glob
import logging
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from dataset.node_chain import NODE_CHAIN_COLUMNS, NODE_CHAIN_INDEX, NODE_CHAIN_TABLE

PARTS = ("test", "valid", "train")


def node_features(index, tx, recv, first, last):
    """``[len(index), len(NODE_CHAIN_COLUMNS)]`` float32 for chain table rows ``index`` (-1 -> zeros)."""
    known = index >= 0
    k = np.where(known, index, 0)
    d = np.asarray(tx[k], dtype=np.float64)
    life = np.asarray(last[k], dtype=np.float64) - np.asarray(first[k], dtype=np.float64) + 1.0
    out = np.zeros((len(index), len(NODE_CHAIN_COLUMNS)), dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[:, 0] = np.log1p(d)
        out[:, 1] = np.log(np.maximum(d, 1.0) / np.maximum(life, 1.0))
        out[:, 2] = np.log(np.maximum(life, 1.0))
        out[:, 3] = np.asarray(recv[k], dtype=np.float64) / np.maximum(d, 1.0)
    out[~known] = 0.0
    return out


def chunk_files(directory):
    files = []
    for part in PARTS:
        files.extend(sorted(glob.glob(f"{directory}/{part}_[0-9][0-9][0-9].npz")))
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="/mnt/mydrive/validation-model/v8_node_chain")
    parser.add_argument("--degree", default="/mnt/mydrive/validation-model/v7_chain_degree/degree.npz")
    parser.add_argument("--span", default="/mnt/mydrive/validation-model/v7_chain_span/span.npz")
    parser.add_argument("--out", default="/mnt/mydrive/validation-model/v2/split_v4/chain_features")
    parser.add_argument("--graphs", type=int, default=351501, help="expected number of graphs (0 = do not check)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("node-chain-table")
    out = Path(args.out)
    table_path, index_path = out / NODE_CHAIN_TABLE, out / NODE_CHAIN_INDEX
    if table_path.exists() or index_path.exists():
        raise FileExistsError(f"{table_path} or {index_path} exists; node chain tables are never overwritten")
    files = chunk_files(args.index)
    counts = [(len(z["stems"]), int(z["offsets"][-1])) for z in (np.load(f) for f in files)]
    graphs, nodes = sum(c[0] for c in counts), sum(c[1] for c in counts)
    if args.graphs and graphs != args.graphs:
        raise ValueError(f"{graphs} graphs in {args.index}, expected {args.graphs}: is the pass complete?")
    degree, span = np.load(args.degree), np.load(args.span)
    tx, recv, first, last = degree["tx"], degree["recv"], span["first"], span["last"]
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / (NODE_CHAIN_TABLE + ".tmp")
    table = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16, shape=(nodes, len(NODE_CHAIN_COLUMNS)))
    stems, offsets, status = [], [0], []
    position = known_nodes = unknown = 0
    sums = np.zeros(len(NODE_CHAIN_COLUMNS))
    for path in files:
        z = np.load(path)
        index, kind = z["index"], z["kind"]
        values = node_features(index, tx, recv, first, last)
        table[position:position + len(index)] = values.astype(np.float16)
        stems.extend(z["stems"].tolist())
        offsets.extend((z["offsets"][1:] + position).tolist())
        status.extend(z["status"].tolist())
        position += len(index)
        known = index >= 0
        known_nodes += int(known.sum())
        unknown += int(((kind == 0) & ~known).sum())
        sums += values[known].sum(axis=0, dtype=np.float64)
        logger.info("%s: %d graphs, %d nodes", os.path.basename(path), len(z["stems"]), len(index))
    table.flush()
    del table
    if len(set(stems)) != len(stems):
        raise ValueError("a graph occurs in more than one chunk")
    os.replace(temporary, table_path)
    temporary_index = out / ("tmp_" + NODE_CHAIN_INDEX)
    np.savez(temporary_index, stems=np.array(stems), offsets=np.array(offsets, dtype=np.int64),
             status=np.array(status, dtype=np.uint8), columns=np.array(NODE_CHAIN_COLUMNS))
    os.replace(temporary_index, index_path)
    logger.info("wrote %s: %d graphs, %d nodes, %d with statistics, %d unknown addresses, %d graphs not verified",
                table_path, graphs, nodes, known_nodes, unknown, int(np.count_nonzero(status)))
    logger.info("column means over nodes with statistics: %s",
                dict(zip(NODE_CHAIN_COLUMNS, np.round(sums / max(known_nodes, 1), 3).tolist())))


if __name__ == "__main__":
    main()

"""Column means of a node chain table over the nodes with statistics, for the mean_replace transform.

dataset/node_chain.py ``{"kind": "mean_replace", "means_from": "train"}`` reads
``<means dir>/<table stem>_means_train.json``; this script writes it (and ``..._means_all.json``).
"train" = the graphs of the table's index that are neither validation nor test graphs; the evaluation
graphs are the names stored with GINE v_12_0's validation and test scores (as evaluation/graph_meta.py
split_stems("npz") does), or the split column of graph_meta with --meta. Nodes with statistics: logd > 0.

One sequential read of the table (2.5 GB for split_v4); run it with ``ionice -c3`` next to a training.
Never overwrites an existing means file.

    python data/models/paper/asof/node_chain_means.py --table node_chain_asof_v1.npy [--from train]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

DEV_TREE = Path(__file__).resolve().parents[4]
if str(DEV_TREE) not in sys.path:
    sys.path.insert(0, str(DEV_TREE))

from dataset.node_chain import MEANS_DIR, NODE_CHAIN_COLUMNS, means_path, table_paths  # noqa: E402

SPLIT_PART = "./data/assets/v2/split_v4/test"  # any part: the table name resolves in <split root>/chain_features
REFERENCE_SCORES = "./data/models/v8/gine/v_12_0/scores_{split}.npz"


def evaluation_stems(meta=None):
    if meta:
        z = np.load(meta, allow_pickle=False)
        return set(np.asarray(z["graph_id"])[np.isin(z["split"], ["valid", "test"])].tolist())
    return {s for split in ("valid", "test") for s in np.load(REFERENCE_SCORES.format(split=split))["names"].tolist()}


def table_means(table, offsets, graph_mask, block=20_000_000):
    """Means of every column over the rows (logd > 0) of the graphs selected by ``graph_mask``."""
    row_mask = np.repeat(graph_mask, np.diff(offsets))
    sums, count = np.zeros(len(NODE_CHAIN_COLUMNS)), 0
    for start in range(0, len(table), block):
        values = np.asarray(table[start:start + block], dtype=np.float64)
        keep = row_mask[start:start + block] & (values[:, 0] > 0)
        sums += values[keep].sum(axis=0)
        count += int(keep.sum())
    return dict(zip(NODE_CHAIN_COLUMNS, (sums / max(count, 1)).tolist())), count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", required=True, help="file name in chain_features, or an absolute path")
    parser.add_argument("--from", dest="subset", choices=("train", "all"), default="train")
    parser.add_argument("--meta", help="graph_meta.npz (graph_id, split) instead of the reference score names")
    parser.add_argument("--means-dir", default=MEANS_DIR)
    args = parser.parse_args(argv)
    table_path, index_path = table_paths(SPLIT_PART, args.table)
    out = means_path(table_path, args.subset, args.means_dir)
    if out.exists():
        raise FileExistsError(f"{out} exists; means files are never overwritten")
    index = np.load(index_path, allow_pickle=False)
    stems = index["stems"].tolist()
    if args.subset == "train":
        evaluation = evaluation_stems(args.meta)
        mask = np.array([s not in evaluation for s in stems])
    else:
        mask = np.ones(len(stems), bool)
    started = time.time()
    means, count = table_means(np.load(table_path, mmap_mode="r"), index["offsets"], mask)
    record = {"means": means, "nodes_with_statistics": count, "graphs": int(mask.sum()), "subset": args.subset,
              "table": str(table_path), "index": str(index_path), "seconds": round(time.time() - started, 1),
              "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1))
    tmp.replace(out)
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

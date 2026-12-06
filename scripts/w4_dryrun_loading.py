"""Dry run of the 2024 GINE inputs (plan v1.1 C7) on a few hundred cached graphs: CPU only, no training.

Reads single record files of the graph cache directly (``GraphCache`` is never instantiated, so the cache's
``config.json`` is not rewritten and no split folder is listed): record keys come from ``os.stat`` of the
named ``.gexf`` files plus the split's prune digest. Graph names: pruned training graphs (keys of
``prune.pkl``) and the first validation / test graphs of the stored v_12_0 scores.

For variant (b) (typed graph + per-node chain statistics, edges both ways) and variant (a) (address-only
projection, thesis features, forward edges) it materialises every graph, checks shapes against the configs'
input widths, runs the 2024 network forward in batches of 32, and reports graph sizes (projected edges per
graph, capped transactions), the per-graph CPU time of the projection and the reads.

usage (main repository as cwd, dev worktree first on PYTHONPATH):
  python scripts/w4_dryrun_loading.py --per-split 100,200,200 --out reports/w4/dryrun_loading.json
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

SPLIT_ROOT = Path("./data/assets/v2/split_v4")
CACHE = Path("/mnt/mydrive/validation-model/cache_v4/v1_fanout100_seed42")
CONFIGS = {"a": "models/gnn/gine/hyperparams_2024_a_thesis.json", "b": "models/gnn/gine/hyperparams_2024_b_ours.json"}


def main(argv=None):
    from torch_geometric.data import Batch

    from dataset.graph_cache import (THESIS_MAX_PAIRS_PER_TX, graph_key, materialize, materialize_thesis,
                                     project_address_graph, prune_digest, record_name)
    from dataset.node_chain import NodeChainStore
    from models.gnn.gat.hyperparams import GatHyperParams
    from models.gnn.gat.model import build_model
    from models.gnn.gat.train_gat import input_dims

    parser = argparse.ArgumentParser()
    parser.add_argument("--per-split", default="100,200,200", help="graphs from train (pruned), valid, test")
    parser.add_argument("--dev", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    counts = dict(zip(("train", "valid", "test"), (int(v) for v in args.per_split.split(","))))
    if sum(counts.values()) > 500:
        raise SystemExit("at most 500 graphs")
    torch.manual_seed(0)
    started = time.time()
    with open(SPLIT_ROOT / "prune.pkl", "rb") as handle:
        prune = pickle.load(handle)
    names = {"train": sorted(prune)[:counts["train"]]}
    for split in ("valid", "test"):
        stored = np.load(f"data/models/v8/gine/v_12_0/scores_{split}.npz", allow_pickle=False)
        names[split] = stored["names"].tolist()[:counts[split]]
    report = {"graphs": {s: len(v) for s, v in names.items()}, "variants": {}}
    hyper = {v: GatHyperParams(Path(args.dev) / path) for v, path in CONFIGS.items()}
    dims = {v: input_dims(h) for v, h in hyper.items()}
    models = {v: build_model(h.model, *dims[v]).eval() for v, h in hyper.items()}
    records, read_seconds = {}, 0.0
    for split, stems in names.items():
        for stem in stems:
            key = graph_key(SPLIT_ROOT / split / f"{stem}.gexf")
            exclude = prune.get(stem) if split == "train" else None
            if exclude is not None and len(exclude):
                key = key + (prune_digest(exclude),)
            t = time.time()
            records[(split, stem)] = torch.load(CACHE / record_name(key), weights_only=True)
            read_seconds += time.time() - t
    report["record_read_seconds"] = round(read_seconds, 2)
    stores = {split: NodeChainStore(SPLIT_ROOT / split, names[split]) for split in names}

    for variant in ("b", "a"):
        datas, sizes, seconds = [], [], []
        for split, stems in names.items():
            for i, stem in enumerate(stems):
                record = records[(split, stem)]
                t = time.time()
                if variant == "b":
                    data = materialize(record, 0, "time_of_day", "typed_chain", "both",
                                       node_chain=stores[split].rows(i))
                else:
                    src, _, _ = project_address_graph(record, None)
                    data = materialize_thesis(record, 0, "forward", THESIS_MAX_PAIRS_PER_TX, 42, stem)
                    sizes.append({"typed_nodes": int(record["x"].size(0)), "nodes": int(data.num_nodes),
                                  "edges": int(data.edge_index.size(1)), "uncapped_edges": int(len(src))})
                seconds.append(time.time() - t)
                assert data.x.size(1) == dims[variant][0] and data.edge_attr.size(1) == dims[variant][1], variant
                assert int(data.target_mask.sum()) == 1, (split, stem)
                datas.append(data)
        t = time.time()
        with torch.no_grad():
            outputs = [models[variant](Batch.from_data_list(datas[i:i + 32])) for i in range(0, len(datas), 32)]
        forward = time.time() - t
        out = torch.cat(outputs)
        entry = {"config": CONFIGS[variant], "input_dims": dims[variant],
                 "parameters": sum(p.numel() for p in models[variant].parameters()),
                 "graphs": len(datas), "finite_outputs": bool(torch.isfinite(out).all()),
                 "materialize_ms_per_graph": {"median": round(1000 * float(np.median(seconds)), 3),
                                              "p99": round(1000 * float(np.quantile(seconds, 0.99)), 3),
                                              "max": round(1000 * float(np.max(seconds)), 3)},
                 "forward_seconds_cpu": round(forward, 2),
                 "nodes_per_graph": {"median": float(np.median([d.num_nodes for d in datas])),
                                     "max": int(max(d.num_nodes for d in datas))},
                 "edges_per_graph": {"median": float(np.median([d.edge_index.size(1) for d in datas])),
                                     "p99": float(np.quantile([d.edge_index.size(1) for d in datas], 0.99)),
                                     "max": int(max(d.edge_index.size(1) for d in datas))}}
        if sizes:
            edges = np.array([s["edges"] for s in sizes])
            uncapped = np.array([s["uncapped_edges"] for s in sizes])
            typed = np.array([s["typed_nodes"] for s in sizes])
            entry["projection"] = {
                "graphs_with_capped_transactions": int((uncapped > edges).sum()),
                "uncapped_edges": {"median": float(np.median(uncapped)), "max": int(uncapped.max())},
                "edges_per_typed_node": {"median": float(np.median(edges / np.maximum(typed, 1))),
                                         "max": float((edges / np.maximum(typed, 1)).max())},
                "graphs_without_edges": int((edges == 0).sum())}
        report["variants"][variant] = entry
    report["seconds"] = round(time.time() - started, 1)
    print(json.dumps(report, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.exit(main())

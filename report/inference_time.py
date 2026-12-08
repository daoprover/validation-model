"""Inference time per address (plan §8.8), CPU only.

Tree models: for a random sample of test graphs, time (1) reading the cached record, (2) the graph-level
features v1-v3 from the record (models.tabular.features.record_features_v3), (3) the chain columns
(lookup of the stored per-graph chain rows; deployment needs a counterparty index instead, not measured),
and (4) scoring one graph with the stored tree models (single-row latency) and a batch (throughput).
GNNs: per-graph scoring time from the timestamps of the stored GPU scoring jobs (no GPU used here).
Not measured: building the graph of a new address from the node (address index / electrs) and the
chain-statistics lookup of its counterparties.

usage: python /home/sempai/Projects/vm-dev/report/inference_time.py reports/inference_time.json
"""

import json
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/sempai/Projects/vm-run-w2")

import numpy as np

CACHE = Path("/mnt/mydrive/validation-model/cache_v4/v1_fanout100_seed42")
TEST_DIR = Path("data/assets/v2/split_v4/test")
FEATURES = Path("/mnt/mydrive/validation-model/paper_run/features")
SAMPLE = 200
TREES = {"tree_v3 (v_8_0)": ("data/models/v5/tabular/v_8_0", "v3"), "tree_v5 (v_11_0)": ("data/models/v7/tabular/v_11_0", "v5"),
         "tree_v4a_exact (v_17_0)": ("data/models/paper/tabular/v_17_0", "v4a_exact")}
# GPU scoring jobs (warm page cache): file pairs written by score_gnn.sh, (start of split, end of split, graphs)
GNN_JOBS = [("GINE (as-of, exact table)", "09:30:33", "09:31:59", "09:33:22"),
            ("GINE v_12_0 on exact table", "09:33:22", "09:34:54", "09:36:14"),
            ("SAGE+AE v_12_0 on exact table", "09:36:14", "09:37:44", "09:39:06")]


def seconds(t):
    h, m, s = map(int, t.split(":"))
    return h * 3600 + m * 60 + s


def main(out):
    import torch

    from dataset.graph_cache import record_name
    from models.tabular.features import record_features_v3

    meta = np.load("runs/graph_meta.npz", allow_pickle=False)
    test_ids = meta["graph_id"][meta["split"] == "test"]
    rng = np.random.default_rng(42)
    sample = rng.choice(test_ids, SAMPLE, replace=False)
    read_t, feat_t, sizes, nodes = [], [], [], []
    for stem in sample:
        stat = os.stat(TEST_DIR / f"{stem}.gexf")  # test graphs are never pruned: key = (stem, size, mtime)
        path = CACHE / record_name((stem, stat.st_size, stat.st_mtime_ns))
        t0 = time.perf_counter()
        record = torch.load(path, weights_only=False)
        t1 = time.perf_counter()
        record_features_v3(record)
        t2 = time.perf_counter()
        read_t.append(t1 - t0), feat_t.append(t2 - t1), sizes.append(path.stat().st_size), nodes.append(int(record["x"].shape[0]))
    result = {"sample_graphs": SAMPLE, "record": {
        "read_ms_median": 1000 * float(np.median(read_t)), "read_ms_p95": 1000 * float(np.percentile(read_t, 95)),
        "record_kb_median": float(np.median(sizes)) / 1024, "nodes_median": float(np.median(nodes)),
        "nodes_p95": float(np.percentile(nodes, 95))},
        "graph_features_v3": {"ms_median": 1000 * float(np.median(feat_t)), "ms_p95": 1000 * float(np.percentile(feat_t, 95)),
                              "ms_mean": 1000 * float(np.mean(feat_t))},
        "trees": {}, "gnn": {}, "not_measured": [
            "graph construction for a new address from the node (needs an address index such as electrs)",
            "chain statistics of a new address's counterparties (needs the 156.8M-address tip/as-of tables or an index)"]}
    for label, (run, fs) in TREES.items():
        model = pickle.load(open(f"{run}/model.pkl", "rb"))
        z = np.load(FEATURES / f"{fs}_test.npz", allow_pickle=False)
        x = z["X"].astype(np.float64)
        single = []
        for i in range(200):
            t0 = time.perf_counter()
            model.estimator.predict_proba(x[i:i + 1])
            single.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        model.estimator.predict_proba(x)
        batch = time.perf_counter() - t0
        result["trees"][label] = {"single_graph_ms_median": 1000 * float(np.median(single)),
                                  "batch_us_per_graph": 1e6 * batch / len(x), "batch_graphs": int(len(x)),
                                  "columns": int(x.shape[1])}
    for label, start, mid, end in GNN_JOBS:
        valid_s, test_s = seconds(mid) - seconds(start), seconds(end) - seconds(mid)
        result["gnn"][label] = {"valid_seconds": valid_s, "test_seconds": test_s,
                                "ms_per_graph_valid": 1000 * valid_s / 44482, "ms_per_graph_test": 1000 * test_s / 43800,
                                "note": "GPU (RTX 4070), batch 64, warm page cache; includes reading the cached records and "
                                        "the node table; from runs/logs/score_exact_w2_20261206.log and the npz mtimes in "
                                        "/mnt/mydrive/validation-model/paper_run/rescore/"}
    feat = result["graph_features_v3"]["ms_median"] + result["record"]["read_ms_median"]
    result["summary"] = {"tree_per_address_ms": feat + result["trees"]["tree_v5 (v_11_0)"]["single_graph_ms_median"],
                         "gnn_per_address_ms_batched": result["gnn"]["GINE v_12_0 on exact table"]["ms_per_graph_test"]}
    Path(out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "reports/inference_time.json")

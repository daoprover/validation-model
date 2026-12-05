"""What does the GNN with per-node chain statistics (node_features typed_chain) rely on?

The four statistics of an address (logd, lograte, loglife, recv_share) are precise enough to identify
it, so a model could memorize the counterparties of the training anomalies instead of learning what
kind of address a neighbour is. The trained model is scored on the test split with its node
statistics changed at test time only (no retraining):

    exact          unchanged (must reproduce scores_test.npz)
    zero           all statistics removed (the "has statistics" flag stays)
    coarse_half    log columns rounded to 0.5, recv_share to 0.1  (an address is no longer identifiable)
    coarse_one     log columns rounded to 1.0, recv_share to 0.25
    jitter         Gaussian noise: sd 0.25 on the log columns, 0.05 on recv_share
    mean_<column>  one column replaced by its mean over the nodes with statistics
    shuffle        statistics permuted among the address nodes of each graph (same values per graph,
                   wrong nodes): does the place of a statistic in the graph matter?
    asof           statistics as of each graph's own time (node_chain_asof_v1.npy, built by
                   build_node_chain_asof.py) given to the model trained on statistics to the chain tip

Metrics: AP, ROC AUC, era-neutral AP, and AP on the test graphs that share no counterparty with any
training graph. Output: <run dir>/perturb_node_chain.json

usage: perturb_node_chain.py <hyperparams.json> [variant ...]
"""
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, ".")
from dataset.node_chain import NODE_CHAIN_COLUMNS, NodeChainStore
from evaluation.ensemble import split_years
from evaluation.families import WHITE
from evaluation.time_match import time_matched_metrics
from models.gnn.gat.hyperparams import GatHyperParams
from models.gnn.gat.test_gat import TestGAT

SHARED = "data/models/v7/test_shared_with_train.npz"
LOG_COLUMNS = [NODE_CHAIN_COLUMNS.index(c) for c in ("logd", "lograte", "loglife")]
SHARE = NODE_CHAIN_COLUMNS.index("recv_share")
# Column means over the nodes with statistics (build_node_chain_features.log).
MEANS = {"logd": 3.476, "lograte": -5.601, "loglife": 8.933, "recv_share": 0.57}


def _round(values, log_step, share_step):
    out = values.clone()
    out[:, LOG_COLUMNS] = torch.round(out[:, LOG_COLUMNS] / log_step) * log_step
    out[:, SHARE] = torch.round(out[:, SHARE] / share_step) * share_step
    return out


def transform(variant, values, idx):
    """``values``: [nodes, 4] statistics of graph ``idx`` (zeros on nodes without statistics)."""
    has = values[:, NODE_CHAIN_COLUMNS.index("logd")] > 0   # an address seen on the chain has logd >= log(2)
    if variant == "exact":
        return values
    if variant == "zero":
        return torch.zeros_like(values)
    if variant == "coarse_half":
        return _round(values, 0.5, 0.1)
    if variant == "coarse_one":
        return _round(values, 1.0, 0.25)
    if variant == "jitter":
        generator = torch.Generator().manual_seed(1000 + idx)
        noise = torch.randn(values.shape, generator=generator)
        noise[:, LOG_COLUMNS] *= 0.25
        noise[:, SHARE] *= 0.05
        return torch.where(has.unsqueeze(1), values + noise, values)
    if variant.startswith("mean_"):
        column = variant[len("mean_"):]
        out = values.clone()
        out[has, NODE_CHAIN_COLUMNS.index(column)] = MEANS[column]
        return out
    if variant == "shuffle":
        generator = torch.Generator().manual_seed(2000 + idx)
        rows = torch.nonzero(has).view(-1)
        out = values.clone()
        out[rows] = values[rows[torch.randperm(len(rows), generator=generator)]]
        return out
    raise ValueError(f"unknown variant {variant!r}")


class Perturbed:
    """Stands in for the dataset's NodeChainStore."""

    def __init__(self, store, asof=None):
        self.store = store
        self.asof = asof
        self.variant = "exact"

    def rows(self, idx):
        if self.variant == "asof":
            return self.asof.rows(idx)
        return transform(self.variant, self.store.rows(idx), idx)


ASOF_TABLE = "node_chain_asof_v1.npy"
VARIANTS = ("exact", "zero", "coarse_half", "coarse_one", "jitter", "shuffle",
            "mean_logd", "mean_lograte", "mean_loglife", "mean_recv_share", "asof")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("perturb")
    hyperparams = GatHyperParams(Path(sys.argv[1]))
    variants = sys.argv[2:] or VARIANTS
    out_path = Path(hyperparams.testing.model_path).parent / "perturb_node_chain.json"
    out = json.load(open(out_path)) if out_path.exists() else {}

    tester = TestGAT(hyperparams, logger, check_leakage=False)
    dataset = tester.loader.dataset
    asof = (NodeChainStore(dataset.base_dir, [key[0] for key in dataset.keys], table=ASOF_TABLE)
            if "asof" in variants else None)
    dataset.node_chain = perturbed = Perturbed(dataset.node_chain, asof)
    anomaly_id = int(tester.label_encoder.transform(["anomaly"])[0])
    names = [key[0] for key in dataset.keys]
    y = np.array([label != WHITE for label in dataset.raw_labels], dtype=int)
    shared = np.load(SHARED)
    by_name = dict(zip(shared["names"].tolist(), shared["shared"].tolist()))
    none = np.array([by_name[n] == 0 for n in names])
    years = split_years({"members": [{"hyperparams": sys.argv[1]}]}, "test", names, logger)
    stored = np.load(Path(hyperparams.testing.model_path).parent / "scores_test.npz")
    stored_scores = dict(zip(stored["names"].tolist(), stored["scores"].tolist()))

    for variant in variants:
        if variant in out:
            continue
        perturbed.variant = variant
        _, probs = tester.scores(tester.loader)
        scores = probs[:, anomaly_id].astype(np.float64)
        matched = time_matched_metrics(y, scores, years)
        out[variant] = {"ap": float(average_precision_score(y, scores)), "auc": float(roc_auc_score(y, scores)),
                        "tm_ap": matched["average_precision"], "tm_auc": matched["roc_auc"],
                        "ap_no_overlap": float(average_precision_score(y[none], scores[none])),
                        "ap_overlap": float(average_precision_score(y[~none], scores[~none]))}
        if variant == "exact":
            out[variant]["max_difference_to_stored_scores"] = float(
                np.abs(scores - np.array([stored_scores[n] for n in names])).max())
        logger.info("%s %s", variant, json.dumps(out[variant]))
        with open(str(out_path) + ".tmp", "w") as handle:
            json.dump(out, handle, indent=1)
        os.replace(str(out_path) + ".tmp", out_path)


if __name__ == "__main__":
    main()

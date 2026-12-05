"""Family hold-out: can a model detect ransomware families it has never seen?

For every group in ``evaluation.holdout_groups`` a model is trained with that
group removed from training and validation (``training.exclude_families``),
in its own run directory ``<checkpoint_dir>/<version>_<prefix>_<group>``.
Then:

- the threshold is chosen on validation (max F1, group still excluded);
- **held-out**: every graph of the group (from train, valid and test; the model
  saw none of them) is scored against the *test* white graphs: AP, ROC AUC and
  recall at the threshold;
- **seen**: the test set without the group, with the usual per-family report.

Each group writes ``holdout.json`` into its run directory, and a summary of
all groups goes to ``<checkpoint_dir>/<version>_<prefix>_summary.json``.
Existing runs are resumed or reused, never overwritten.
"""

import json
import re
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

from evaluation.families import WHITE, family_report, in_group
from models.gnn.gat.hyperparams import GatHyperParams
from models.gnn.gat.threshold import choose_threshold


def group_slug(group):
    return "-".join(re.sub(r"[^0-9A-Za-z]+", "", spec.replace("source:", "src")) or "x" for spec in group)


def gnn_scorer(hyperparams, model_path, logger):
    """``scores(dataset, indices)`` -> P(anomaly) of a trained GNN, in ``indices`` order."""
    import torch
    from torch_geometric.loader import DataLoader

    from dataset.graph_cache import NodeBudgetBatchSampler
    from models.gnn.gat.model import build_model
    from models.gnn.gat.train_gat import input_dims
    from tester.tester import Tester

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    node_dim, edge_dim = input_dims(hyperparams)
    model = build_model(hyperparams.model, node_dim, edge_dim, 2).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    tester = Tester(device, model, logger)
    anomaly_id = int(LabelEncoder().fit(["anomaly", "white"]).transform(["anomaly"])[0])

    def scores(dataset, indices):
        if not indices:
            return np.array([])
        subset = torch.utils.data.Subset(dataset, indices)
        loader = DataLoader(subset, batch_sampler=NodeBudgetBatchSampler(
            [dataset.num_nodes[i] for i in indices], hyperparams.testing.batch_size,
            getattr(hyperparams.training, "max_nodes_per_batch", None), shuffle=False))
        labels, probs = tester.scores(loader)
        expected = np.array([dataset.encoded[i] for i in indices])
        if not np.array_equal(labels, expected):
            raise RuntimeError("Scored graphs are not in the requested order")
        return probs[:, anomaly_id]

    return scores


def _evaluate_group(group, score, datasets, evaluation, logger):
    """``score(split, indices)`` -> P(anomaly); returns the hold-out report of one group."""
    valid = datasets["valid"]
    valid_keep = [i for i, raw in enumerate(valid.raw_labels) if not in_group(raw, group)]
    valid_scores = score("valid", valid_keep)
    y_valid = np.array([valid.raw_labels[i] != WHITE for i in valid_keep], dtype=int)
    threshold = choose_threshold(y_valid, valid_scores)["chosen"]["threshold"]

    test = datasets["test"]
    test_whites = [i for i, raw in enumerate(test.raw_labels) if raw == WHITE]
    white_scores = score("test", test_whites)
    held_scores, held_labels = [], []
    for split in ("train", "valid", "test"):
        members = [i for i, raw in enumerate(datasets[split].raw_labels) if in_group(raw, group)]
        held_scores.append(score(split, members))
        held_labels += [datasets[split].raw_labels[i] for i in members]
    held = np.concatenate(held_scores) if held_scores else np.array([])
    y = np.concatenate([np.ones(len(held)), np.zeros(len(white_scores))])
    both = np.concatenate([held, white_scores])
    held_out = {
        "graphs": int(len(held)),
        "test_whites": int(len(white_scores)),
        "base_rate": float(y.mean()) if len(y) else None,
        "ap": float(average_precision_score(y, both)) if 0 < y.sum() < len(y) else None,
        "roc_auc": float(roc_auc_score(y, both)) if 0 < y.sum() < len(y) else None,
        "recall": float((held >= threshold).mean()) if len(held) else None,
        "false_alarm_rate": float((white_scores >= threshold).mean()) if len(white_scores) else None,
        "families": family_report(held_labels + [WHITE] * len(white_scores), both, threshold,
                                  tuple(evaluation.dominant_families), 1)["per_family"],
    }
    seen = [i for i, raw in enumerate(test.raw_labels) if not in_group(raw, group)]
    seen_report = family_report([test.raw_labels[i] for i in seen], score("test", seen), threshold,
                                tuple(evaluation.dominant_families), evaluation.min_family_count)
    logger.info("Hold-out %s: held-out AP %s (base rate %.3f, %s graphs), recall %.3f at threshold %.3f; "
                "seen-family test AP %.4f", group, held_out["ap"] and round(held_out["ap"], 4),
                held_out["base_rate"] or 0, held_out["graphs"], held_out["recall"] or 0, threshold,
                seen_report["ap"])
    return {"group": group, "threshold": threshold, "held_out": held_out, "seen_test": seen_report}


def family_holdout(hyperparams_path, logger, kind="gnn", groups=None):
    """Train and evaluate one model per hold-out group; ``kind`` is ``gnn`` or ``tabular``."""
    from models.gnn.gat.train_gat import GatTrainer, cached_dataset, graph_cache

    base = GatHyperParams(hyperparams_path)
    groups = groups or base.evaluation.holdout_groups
    if not groups:
        raise ValueError("No evaluation.holdout_groups configured")
    summary_path = (Path(base.training.checkpoint_dir) /
                    f"{base.meta.version}_{base.evaluation.holdout_version_prefix}_summary.json")
    results = []
    for group in groups:
        hyperparams = GatHyperParams(hyperparams_path)
        hyperparams.training.exclude_families = list(group)
        hyperparams.meta.version = f"{base.meta.version}_{base.evaluation.holdout_version_prefix}_{group_slug(group)}"
        run_dir = Path(hyperparams.training.checkpoint_dir) / hyperparams.meta.version
        report_path = run_dir / "holdout.json"
        if report_path.exists():
            logger.info("Hold-out %s already evaluated in %s", group, run_dir)
            results.append(json.loads(report_path.read_text()))
            continue
        encoder = LabelEncoder().fit(["anomaly", "white"])
        if kind == "gnn":
            outcome = GatTrainer(hyperparams, logger).train_gat()
            cache = graph_cache(hyperparams, logger)
            datasets = {name: cached_dataset(hyperparams, getattr(hyperparams.dataset, name), encoder, logger, cache)
                        for name in ("train", "valid", "test")}
            scorer = gnn_scorer(hyperparams, outcome["best_model_path"], logger)

            def score(split, indices, scorer=scorer, datasets=datasets):
                return scorer(datasets[split], indices)
        elif kind == "tabular":
            from models.tabular.train_tabular import train_tabular

            _, model, rows, datasets = train_tabular(hyperparams, logger)

            def score(split, indices, model=model, rows=rows):
                return model.scores([rows[split][i] for i in indices]) if indices else np.array([])
        else:
            raise ValueError("kind must be 'gnn' or 'tabular'")
        report = {"kind": kind, "version": hyperparams.meta.version, **_evaluate_group(
            group, score, datasets, hyperparams.evaluation, logger),
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        report_path.write_text(json.dumps(report, indent=2))
        results.append(report)
    summary_path.write_text(json.dumps({"kind": kind, "config": str(hyperparams_path), "groups": [
        {"group": r["group"], "held_out_ap": r["held_out"]["ap"], "held_out_base_rate": r["held_out"]["base_rate"],
         "held_out_recall": r["held_out"]["recall"], "held_out_graphs": r["held_out"]["graphs"],
         "seen_test_ap": r["seen_test"]["ap"], "seen_macro_ap": r["seen_test"]["macro_ap"]} for r in results]},
        indent=2))
    return results

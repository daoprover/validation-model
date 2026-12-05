"""Gradient-boosting baseline on per-graph tabular features (``models/tabular/features.py``).

The baseline a graph model has to beat: same splits, same family exclusions and
family weights, same threshold rule (max F1 on validation) and the same
per-family test report as the GNNs. A small grid of tree settings is compared
on validation (``training.monitor``); the test set is only scored at the end.
"""

import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

from evaluation.families import WHITE, family_report, family_weights, format_report, in_group
from models.gnn.gat.threshold import choose_threshold
from models.tabular.features import feature_table, to_matrix

GRID = [
    {"learning_rate": 0.05, "max_leaf_nodes": 31, "l2_regularization": 0.0},
    {"learning_rate": 0.05, "max_leaf_nodes": 63, "l2_regularization": 1.0},
    {"learning_rate": 0.1, "max_leaf_nodes": 31, "l2_regularization": 1.0},
    {"learning_rate": 0.03, "max_leaf_nodes": 127, "l2_regularization": 1.0},
]
# ``training.tabular_grid: "wide"``: GRID plus deeper, slower and more regularized trees.
GRID_WIDE = GRID + [
    {"learning_rate": 0.02, "max_leaf_nodes": 255, "l2_regularization": 1.0, "min_samples_leaf": 40},
    {"learning_rate": 0.03, "max_leaf_nodes": 127, "l2_regularization": 3.0, "min_samples_leaf": 50,
     "max_features": 0.7},
    {"learning_rate": 0.05, "max_leaf_nodes": 63, "l2_regularization": 3.0, "min_samples_leaf": 100,
     "max_features": 0.5},
    {"learning_rate": 0.02, "max_leaf_nodes": 127, "l2_regularization": 0.5, "min_samples_leaf": 20,
     "max_features": 0.8},
]


def _validation_score(monitor, raw_labels, scores, evaluation):
    if monitor in ("val_macro_family_ap", "val_ap_without_dominant", "val_macro_family_recall"):
        report = family_report(raw_labels, scores, 0.5, tuple(evaluation.dominant_families),
                               evaluation.min_family_count)
        key = {"val_macro_family_ap": "macro_ap", "val_ap_without_dominant": "ap_without_dominant",
               "val_macro_family_recall": "macro_recall"}[monitor]
        return report[key]
    y = np.array([label != WHITE for label in raw_labels], dtype=int)
    return float(average_precision_score(y, scores))


class TabularModel:
    """Fitted classifier plus the feature columns; ``scores(rows)`` gives P(anomaly)."""

    def __init__(self, estimator, columns, include_time, feature_set="v1"):
        self.estimator, self.columns, self.include_time = estimator, columns, include_time
        self.feature_set = feature_set

    def scores(self, rows):
        matrix, columns = to_matrix(rows, self.include_time, getattr(self, "feature_set", "v1"))
        assert columns == self.columns
        return self.estimator.predict_proba(matrix)[:, 1]


def train_tabular(hyperparams, logger, include_time=False):
    """Fit, choose the threshold on validation, test; results go to ``<checkpoint_dir>/<version>/``."""
    from models.gnn.gat.train_gat import cached_dataset, graph_cache

    training, evaluation = hyperparams.training, hyperparams.evaluation
    run_dir = Path(training.checkpoint_dir) / hyperparams.meta.version
    if (run_dir / "model.pkl").exists():
        raise FileExistsError(f"{run_dir} already holds a tabular model; change meta.version")
    run_dir.mkdir(parents=True, exist_ok=True)
    encoder = LabelEncoder().fit(["anomaly", "white"])
    cache = graph_cache(hyperparams, logger)
    datasets = {name: cached_dataset(hyperparams, getattr(hyperparams.dataset, name), encoder, logger, cache)
                for name in ("train", "valid", "test")}
    excluded = list(getattr(training, "exclude_families", []) or [])
    feature_set = getattr(training, "feature_set", "v1")
    rows = {name: feature_table(dataset, logger=logger, feature_set=feature_set) for name, dataset in datasets.items()}
    keep = {name: [i for i, raw in enumerate(dataset.raw_labels) if not (excluded and in_group(raw, excluded))]
            for name, dataset in datasets.items() if name != "test"}

    def part(name, indices=None):
        dataset = datasets[name]
        indices = range(len(dataset)) if indices is None else indices
        raw = [dataset.raw_labels[i] for i in indices]
        matrix, columns = to_matrix([rows[name][i] for i in indices], include_time, feature_set)
        return matrix, np.array([label != WHITE for label in raw], dtype=int), raw, columns

    x_train, y_train, raw_train, columns = part("train", keep["train"])
    x_valid, y_valid, raw_valid, _ = part("valid", keep["valid"])
    x_test, y_test, raw_test, _ = part("test")
    logger.info("Tabular baseline: %s features; train %s (%s anomalies), valid %s, test %s; excluded %s",
                len(columns), len(y_train), int(y_train.sum()), len(y_valid), len(y_test), excluded or "none")

    weights = np.where(y_train == 1, len(y_train) / (2 * y_train.sum()), len(y_train) / (2 * (1 - y_train).sum()))
    balance = getattr(training, "family_balance", None)
    if balance:
        weights = weights * np.array(family_weights(raw_train, power=balance.get("power", 0.0), cap=balance.get("cap")))

    monitor = getattr(training, "monitor", "val_average_precision")
    best, trials = None, []
    grid = GRID_WIDE if getattr(training, "tabular_grid", None) == "wide" else GRID
    for params in grid:
        estimator = HistGradientBoostingClassifier(max_iter=2000, early_stopping=True, validation_fraction=0.1,
                                                   n_iter_no_change=50, random_state=training.seed, **params)
        started = time.time()
        estimator.fit(x_train, y_train, sample_weight=weights)
        valid_scores = estimator.predict_proba(x_valid)[:, 1]
        value = _validation_score(monitor, raw_valid, valid_scores, evaluation)
        trials.append({**params, "iterations": int(estimator.n_iter_), monitor: value,
                       "seconds": round(time.time() - started, 1)})
        logger.info("Tabular %s: %s %.4f (%s iterations)", params, monitor, value, estimator.n_iter_)
        if best is None or (math.isfinite(value) and value > best[0]):
            best = (value, estimator, valid_scores)
    _, estimator, valid_scores = best
    model = TabularModel(estimator, columns, include_time, feature_set)

    criterion = getattr(getattr(hyperparams, "testing", None), "threshold_criterion", "f1")
    threshold = choose_threshold(y_valid, valid_scores, criterion)["chosen"]["threshold"]
    test_scores = model.scores([rows["test"][i] for i in range(len(datasets["test"]))])
    report = family_report(raw_test, test_scores, threshold, tuple(evaluation.dominant_families),
                           evaluation.min_family_count)
    logger.info("Tabular baseline test (threshold %.4f from validation):\n%s", threshold, format_report(report))
    result = {
        "version": hyperparams.meta.version, "include_time": include_time, "excluded_families": excluded,
        "family_balance": balance, "monitor": monitor, "trials": trials, "threshold": threshold,
        "threshold_criterion": criterion, "feature_set": feature_set,
        "test_roc_auc": float(roc_auc_score(y_test, test_scores)), "test_families": report,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(run_dir / "model.pkl", "wb") as handle:
        pickle.dump(model, handle)
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    return result, model, rows, datasets

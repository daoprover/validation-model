"""Gradient-boosting baseline on per-graph tabular features (``models/tabular/features.py``).

The baseline a graph model has to beat: same splits, same family exclusions and
family weights, same threshold rule (max F1 on validation) and the same
per-family test report as the GNNs. A small grid of tree settings is compared
on validation (``training.monitor``); the test set is only scored at the end.

Plan v1.1 additions (all off by default, so earlier configs train exactly as before):
- ``training.estimator``: "hgb" (default), "logreg" (signed log1p, median imputation with missing
  indicators, standardisation, L2 logistic regression; C chosen on validation) or "rf" (random forest;
  depth / leaf size chosen on validation) [C8];
- ``training.features_dir`` + ``training.graph_meta``: read the exported matrices
  ``<features_dir>/<set>_<split>.npz`` (``evaluation/graph_meta.py``) and the raw labels from graph_meta
  instead of the graph cache, which is then never opened [C17]; validation and test scores are written
  to ``scores_{valid,test}.npz`` next to the model;
- ``training.train_names`` / ``training.valid_names``: keep only the listed training / validation graphs
  (forward-in-time arms) [C26].
"""

import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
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


# Plan v1.1 C8 baselines. Logistic regression: inverse L2 strength C. Random forest: 300 trees, sqrt
# features; depth / leaf size by validation (leaf >= 5 keeps the pickled forest small).
GRID_LOGREG = [{"C": c} for c in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)]
GRID_RF = [
    {"max_depth": None, "min_samples_leaf": 5},
    {"max_depth": None, "min_samples_leaf": 20},
    {"max_depth": 20, "min_samples_leaf": 5},
    {"max_depth": 12, "min_samples_leaf": 1},
]
ESTIMATORS = ("hgb", "logreg", "rf")


def signed_log1p_finite(x):
    """sign(x) log1p(|x|) with +-inf -> NaN (imputed afterwards); module level so pipelines pickle."""
    x = np.asarray(x, dtype=np.float64)
    out = np.sign(x) * np.log1p(np.abs(x))
    out[~np.isfinite(out)] = np.nan
    return out


def finite_or_nan(x):
    x = np.array(x, dtype=np.float64)
    x[~np.isfinite(x)] = np.nan
    return x


def make_estimator(kind, params, seed, n_jobs=3):
    """``(estimator, fit keyword for sample weights)`` of one grid point."""
    if kind == "hgb":
        return (HistGradientBoostingClassifier(max_iter=2000, early_stopping=True, validation_fraction=0.1,
                                               n_iter_no_change=50, random_state=seed, **params), "sample_weight")
    if kind == "logreg":
        return Pipeline([
            ("log", FunctionTransformer(signed_log1p_finite)),
            ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000, random_state=seed, **params)),
        ]), "model__sample_weight"
    if kind == "rf":
        return Pipeline([
            ("finite", FunctionTransformer(finite_or_nan)),
            ("model", RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=n_jobs,
                                             random_state=seed, **params)),
        ]), "model__sample_weight"
    raise ValueError(f"training.estimator must be one of {ESTIMATORS}, got {kind!r}")


def _iterations(estimator):
    if hasattr(estimator, "n_iter_"):
        return int(estimator.n_iter_)
    model = estimator.named_steps.get("model") if hasattr(estimator, "named_steps") else None
    if model is not None and hasattr(model, "n_iter_"):
        return int(np.max(model.n_iter_))
    return None


def read_names(path):
    """Graph names from a text file (one per line) or an .npz with ``names``."""
    path = Path(path)
    if path.suffix == ".npz":
        return set(np.load(path, allow_pickle=False)["names"].tolist())
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def read_raw_labels(path):
    """``{graph_id: raw_label}`` from graph_meta: .npz (one array per column, the W1 meta pass output),
    .parquet (needs pyarrow) or .csv / .csv.gz."""
    import csv
    import gzip

    path = Path(path)
    if path.suffix == ".npz":
        table = np.load(path, allow_pickle=False)
        return dict(zip(table["graph_id"].tolist(), table["raw_label"].tolist()))
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(path, columns=["graph_id", "raw_label"]).to_pydict()
        return dict(zip(table["graph_id"], table["raw_label"]))
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as handle:
        return {row["graph_id"]: row["raw_label"] for row in csv.DictReader(handle)}


def load_exported(features_dir, feature_set, split, labels_by_name=None):
    """``(names, raw labels, X float64, columns)`` of ``<features_dir>/<set>_<split>.npz``."""
    from models.tabular.features import FEATURE_SETS, feature_columns

    path = Path(features_dir) / f"{feature_set}_{split}.npz"
    table = np.load(path, allow_pickle=False)
    names = table["names"].tolist()
    columns = table["columns"].tolist()
    # Sets of models/tabular/features.py must match it; other exported sets (e.g. BitcoinHeist features) carry
    # their own column list.
    if feature_set in FEATURE_SETS and columns != list(feature_columns(feature_set)):
        raise ValueError(f"{path}: columns differ from models.tabular.features feature set {feature_set}")
    if "raw_labels" in table.files and len(table["raw_labels"]) == len(names):
        raw = table["raw_labels"].tolist()  # the export's own labels (W1 meta pass) are preferred
    else:
        if labels_by_name is None:
            raise ValueError(f"{path} has no raw_labels; set training.graph_meta")
        missing = [n for n in names if n not in labels_by_name]
        if missing:
            raise KeyError(f"{len(missing)} graphs of {path} are not in graph_meta (e.g. {missing[0]})")
        raw = [labels_by_name[n] for n in names]
    return names, raw, table["X"].astype(np.float64), columns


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

    def __init__(self, estimator, columns, include_time, feature_set="v1", column_subset=None):
        self.estimator, self.columns, self.include_time = estimator, columns, include_time
        self.feature_set = feature_set
        # ``training.feature_columns``: the model reads only these columns of the feature set (plan v1.1 C9).
        self.column_subset = column_subset

    def scores(self, rows):
        matrix, columns = to_matrix(rows, self.include_time, getattr(self, "feature_set", "v1"))
        subset = getattr(self, "column_subset", None)
        if subset:
            matrix, columns = matrix[:, [columns.index(c) for c in subset]], list(subset)
        assert columns == self.columns
        return self.estimator.predict_proba(matrix)[:, 1]

    def scores_matrix(self, matrix, columns=None):
        """P(anomaly) of a feature matrix in ``self.columns`` order (exported matrices, plan v1.1 C17)."""
        if columns is not None:
            assert list(columns) == list(self.columns)
        return self.estimator.predict_proba(matrix)[:, 1]


def train_tabular(hyperparams, logger, include_time=False):
    """Fit, choose the threshold on validation, test; results go to ``<checkpoint_dir>/<version>/``."""
    training, evaluation = hyperparams.training, hyperparams.evaluation
    run_dir = Path(training.checkpoint_dir) / hyperparams.meta.version
    if (run_dir / "model.pkl").exists():
        raise FileExistsError(f"{run_dir} already holds a tabular model; change meta.version")
    excluded = list(getattr(training, "exclude_families", []) or [])
    feature_set = getattr(training, "feature_set", "v1")
    kind = getattr(training, "estimator", "hgb") or "hgb"
    if kind not in ESTIMATORS:
        raise ValueError(f"training.estimator must be one of {ESTIMATORS}, got {kind!r}")
    features_dir = getattr(training, "features_dir", None)
    if features_dir and include_time:
        raise ValueError("include_time needs the graph cache; the exported matrices hold the visible features only")
    restrict = {"train": getattr(training, "train_names", None), "valid": getattr(training, "valid_names", None)}
    restrict = {split: read_names(path) for split, path in restrict.items() if path}
    run_dir.mkdir(parents=True, exist_ok=True)

    rows, datasets, data = None, None, {}
    if features_dir:
        meta_path = getattr(training, "graph_meta", None)
        labels_by_name = read_raw_labels(meta_path) if meta_path else None
        for name in ("train", "valid", "test"):
            names, raw, matrix, columns = load_exported(features_dir, feature_set, name, labels_by_name)
            data[name] = (names, raw, matrix, columns)
    else:
        from models.gnn.gat.train_gat import cached_dataset, graph_cache

        encoder = LabelEncoder().fit(["anomaly", "white"])
        cache = graph_cache(hyperparams, logger)
        datasets = {name: cached_dataset(hyperparams, getattr(hyperparams.dataset, name), encoder, logger, cache)
                    for name in ("train", "valid", "test")}
        rows = {name: feature_table(dataset, logger=logger, feature_set=feature_set)
                for name, dataset in datasets.items()}
        for name, dataset in datasets.items():
            matrix, columns = to_matrix(rows[name], include_time, feature_set)
            data[name] = ([key[0] for key in dataset.keys], list(dataset.raw_labels), matrix, columns)

    subset = getattr(training, "feature_columns", None)
    if subset:
        columns = data["train"][3]
        unknown = [c for c in subset if c not in columns]
        if unknown:
            raise KeyError(f"training.feature_columns not in feature set {feature_set}: {unknown}")
        index = [columns.index(c) for c in subset]
        data = {name: (n, r, m[:, index], list(subset)) for name, (n, r, m, _) in data.items()}

    keep = {}
    for name in ("train", "valid"):
        names, raw = data[name][0], data[name][1]
        allowed = restrict.get(name)
        if allowed is not None:
            unknown = len(allowed - set(names))
            if unknown:
                logger.warning("%s of %s listed %s graphs are not in the split", unknown, len(allowed), name)
        keep[name] = [i for i, label in enumerate(raw)
                      if not (excluded and in_group(label, excluded)) and (allowed is None or names[i] in allowed)]

    def part(name, indices=None):
        names, raw_all, matrix, columns = data[name]
        indices = list(range(len(names))) if indices is None else indices
        raw = [raw_all[i] for i in indices]
        return matrix[indices], np.array([label != WHITE for label in raw], dtype=int), raw, columns

    x_train, y_train, raw_train, columns = part("train", keep["train"])
    x_valid, y_valid, raw_valid, _ = part("valid", keep["valid"])
    x_test, y_test, raw_test, _ = part("test")
    logger.info("Tabular %s: %s features; train %s (%s anomalies), valid %s, test %s; excluded %s; restricted %s",
                kind, len(columns), len(y_train), int(y_train.sum()), len(y_valid), len(y_test), excluded or "none",
                sorted(restrict) or "none")

    weights = np.where(y_train == 1, len(y_train) / (2 * y_train.sum()), len(y_train) / (2 * (1 - y_train).sum()))
    balance = getattr(training, "family_balance", None)
    if balance:
        weights = weights * np.array(family_weights(raw_train, power=balance.get("power", 0.0), cap=balance.get("cap")))

    monitor = getattr(training, "monitor", "val_average_precision")
    best, trials = None, []
    grid = getattr(training, "estimator_grid", None)
    if not grid:
        grid = {"hgb": GRID_WIDE if getattr(training, "tabular_grid", None) == "wide" else GRID,
                "logreg": GRID_LOGREG, "rf": GRID_RF}[kind]
    for params in grid:
        estimator, weight_key = make_estimator(kind, params, training.seed, getattr(training, "n_jobs", 3))
        started = time.time()
        estimator.fit(x_train, y_train, **{weight_key: weights})
        valid_scores = estimator.predict_proba(x_valid)[:, 1]
        value = _validation_score(monitor, raw_valid, valid_scores, evaluation)
        trials.append({**params, "iterations": _iterations(estimator), monitor: value,
                       "seconds": round(time.time() - started, 1)})
        logger.info("Tabular %s %s: %s %.4f (%s iterations)", kind, params, monitor, value, _iterations(estimator))
        if best is None or (math.isfinite(value) and value > best[0]):
            best = (value, estimator, valid_scores)
    _, estimator, valid_scores = best
    model = TabularModel(estimator, columns, include_time, feature_set, list(subset) if subset else None)

    criterion = getattr(getattr(hyperparams, "testing", None), "threshold_criterion", "f1")
    threshold = choose_threshold(y_valid, valid_scores, criterion)["chosen"]["threshold"]
    if features_dir:
        test_scores = model.scores_matrix(x_test, columns)
    else:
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
    if kind != "hgb" or features_dir or restrict or subset:
        result.update({"estimator": kind, "features_dir": features_dir,
                       "restricted": {split: len(names) for split, names in restrict.items()},
                       "training_graphs": len(y_train), "validation_graphs": len(y_valid),
                       "feature_columns": list(subset) if subset else None})
    with open(run_dir / "model.pkl", "wb") as handle:
        pickle.dump(model, handle)
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    if features_dir:
        # Every validation graph is scored (also outside valid_names), so the harness sees the full split.
        for name, scores in (("valid", model.scores_matrix(data["valid"][2], columns)), ("test", test_scores)):
            names, raw = data[name][0], data[name][1]
            np.savez(run_dir / f"scores_{name}.npz", names=np.array(names), labels=np.array(raw),
                     scores=np.asarray(scores, dtype=np.float64))
    return result, model, rows, datasets

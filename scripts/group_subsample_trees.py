"""Tree models retrained on random subsets of training groups (plan W3.3 Tier-2 substitute; C23).

Repeated group splits are Tier 3 (they need a new cache root). This zero-disk complement measures how much the
tree models move when the **training set** changes by whole groups: each draw keeps a random ``--fraction``
(default 0.8) of the training groups (``--group-column`` of graph_meta, default ``louvain_id``), retrains the tree
model exactly as ``models/tabular/train_tabular.py`` does (same grid, class weights, family balance, early
stopping, monitor, F0.5 threshold on validation), and scores validation and test. Validation and test are never
subsampled: test-side variability is the cluster bootstrap's job (rule 1.10).

Inputs, never the graph cache (C17):

* ``--features-dir``: W1's export ``<set>_<split>.npz`` (names, columns, X), from ``evaluation/graph_meta.py``;
* ``--graph-meta``: graph_meta (``.npz``, ``.csv.gz``/``.csv`` or ``.parquet``) with ``graph_id``, ``split``,
  ``raw_label`` and the group column for **train** rows;
* one tabular config per model (feature set, family balance, grid, monitor, exclusions, threshold criterion).

The tree seed stays at the config's ``training.seed`` (42) unless ``--model-seed`` is given, so the spread is the
training-set effect alone. Draw ``d`` uses ``numpy.random.default_rng(draw_seed + d)``.

Output under ``--out`` (must not exist): ``<model>/draw_<d>/scores_{valid,test}.npz`` (names, labels, scores),
``<model>/draw_<d>/result.json``, and ``summary.json`` (per model: AP/AUC on validation and test per draw,
mean, SD, train graphs/anomalies kept).

``full`` subcommand: one fit on the whole training split into a standard tabular run directory
(``model.pkl``, ``result.json``, ``scores_{valid,test}.npz``), e.g. for the v4a seed configs without touching the
cache. With seed 42 (``--run-dir`` to a scratch folder) it must reproduce the stored model's scores (identity
check via ``evaluation/rescore_identity.py compare``) before it is used for new seeds. Note: the export stores X as
float32 while ``train_tabular`` fits on float64, so bit-identity can fail on binning ties; compare with ``--atol``.

Usage (from the main repository; CPU only; run under systemd-run with MemoryMax)::

    OMP_NUM_THREADS=3 python /home/sempai/Projects/vm-dev/scripts/group_subsample_trees.py subsample \\
        --graph-meta runs/graph_meta.npz --features-dir /mnt/mydrive/validation-model/paper_run/features \\
        --configs models/tabular/hyperparams_v4.json models/tabular/hyperparams_v5_f3.json \\
                  models/tabular/hyperparams_v5_f3_fb.json models/tabular/hyperparams_v7_f5.json \\
                  models/tabular/hyperparams_v7_f5_fb.json \\
        --draws 5 --fraction 0.8 --out /mnt/mydrive/validation-model/paper_run/w3_group_subsample
"""

import argparse
import csv
import gzip
import json
import math
import pickle
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

WHITE = "white"
SPLITS = ("train", "valid", "test")


# ------------------------------------------------------------------------------------------- inputs

def read_graph_meta(path, columns):
    """``{column: np.ndarray}`` for ``columns`` from .npz, .csv(.gz) or .parquet."""
    path = Path(path)
    if path.suffix == ".npz":
        z = np.load(path, allow_pickle=False)
        missing = [c for c in columns if c not in z.files]
        if missing:
            raise KeyError(f"{path} lacks {missing}")
        return {c: z[c] for c in columns}
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(path, columns=list(columns))
        return {c: np.asarray(table.column(c).to_pylist(), dtype=object) for c in columns}
    opener = gzip.open if path.suffix == ".gz" else open
    out = {c: [] for c in columns}
    with opener(path, "rt", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in columns if c not in (reader.fieldnames or [])]
        if missing:
            raise KeyError(f"{path} lacks {missing}")
        for row in reader:
            for c in columns:
                out[c].append(row[c])
    return {c: np.asarray(v, dtype=object) for c, v in out.items()}


def load_split(features_dir, feature_set, split, meta_index):
    """``(names, X, columns, raw_labels, rows into graph_meta)`` of one exported matrix."""
    path = Path(features_dir) / f"{feature_set}_{split}.npz"
    z = np.load(path, allow_pickle=False)
    names = z["names"].tolist()
    rows = []
    for name in names:
        key = (split, name)
        if key not in meta_index:
            raise KeyError(f"{path}: {name} is not a {split} graph of graph_meta")
        rows.append(meta_index[key])
    return names, np.asarray(z["X"], dtype=np.float64), z["columns"].tolist(), np.asarray(rows)


def meta_lookup(meta):
    return {(str(s), str(g)): i for i, (s, g) in enumerate(zip(meta["split"], meta["graph_id"]))}


def train_groups(meta, rows, column, max_share):
    groups = np.asarray([str(v) for v in meta[column][rows]], dtype=object)
    bad = np.isin(groups, ["", "-1", "None", "nan"])
    if bad.any():
        raise ValueError(f"{int(bad.sum())} train graphs have no {column} (graph_meta must carry train groups; "
                         f"louvain_id is valid/test-only unless W1 adds it for train)")
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    share = counts.max() / len(groups)
    if share > max_share:
        raise ValueError(f"largest train {column} holds {share:.1%} of train graphs (> {max_share:.0%}): "
                         "subsampling by it would be dominated by one group")
    return inverse, {"groups": int(len(counts)), "largest_share": float(share),
                     "effective_groups": float(len(groups) ** 2 / (counts.astype(float) ** 2).sum())}


# ------------------------------------------------------------------------------------------- model

def config_of(path):
    from models.gnn.gat.hyperparams import GatHyperParams

    return GatHyperParams(Path(path))


def fit_like_train_tabular(hyperparams, x_train, raw_train, x_valid, raw_valid, seed=None):
    """``(estimator, valid scores, trials)``: the model-selection loop of ``train_tabular`` on given matrices.

    Same grid (imported, so it cannot drift), class weights, family balance, early stopping and validation monitor.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    from evaluation.families import family_weights
    from models.tabular.train_tabular import GRID, GRID_WIDE, _validation_score

    training, evaluation = hyperparams.training, hyperparams.evaluation
    y_train = np.array([label != WHITE for label in raw_train], dtype=int)
    weights = np.where(y_train == 1, len(y_train) / (2 * y_train.sum()), len(y_train) / (2 * (1 - y_train).sum()))
    balance = getattr(training, "family_balance", None)
    if balance:
        weights = weights * np.array(family_weights(list(raw_train), power=balance.get("power", 0.0),
                                                    cap=balance.get("cap")))
    monitor = getattr(training, "monitor", "val_average_precision")
    grid = GRID_WIDE if getattr(training, "tabular_grid", None) == "wide" else GRID
    seed = training.seed if seed is None else seed
    best, trials = None, []
    for params in grid:
        estimator = HistGradientBoostingClassifier(max_iter=2000, early_stopping=True, validation_fraction=0.1,
                                                   n_iter_no_change=50, random_state=seed, **params)
        started = time.time()
        estimator.fit(x_train, y_train, sample_weight=weights)
        valid_scores = estimator.predict_proba(x_valid)[:, 1]
        value = _validation_score(monitor, list(raw_valid), valid_scores, evaluation)
        trials.append({**params, "iterations": int(estimator.n_iter_), monitor: value,
                       "seconds": round(time.time() - started, 1)})
        if best is None or (math.isfinite(value) and value > best[0]):
            best = (value, estimator, valid_scores)
    return best[1], best[2], trials


def excluded_mask(raw_labels, hyperparams):
    from evaluation.families import in_group

    excluded = list(getattr(hyperparams.training, "exclude_families", []) or [])
    return np.array([bool(excluded) and in_group(raw, excluded) for raw in raw_labels], dtype=bool), excluded


def metrics(raw_labels, scores):
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.array([label != WHITE for label in raw_labels], dtype=int)
    return {"ap": float(average_precision_score(y, scores)), "roc_auc": float(roc_auc_score(y, scores))}


def save_scores(path, names, raw_labels, scores):
    np.savez(path, names=np.array(names), labels=np.array([str(x) for x in raw_labels]),
             scores=np.asarray(scores, dtype=np.float64))


class Data:
    """The three exported splits of one feature set, joined to graph_meta labels."""

    def __init__(self, features_dir, feature_set, meta, index):
        self.parts = {}
        columns = None
        for split in SPLITS:
            names, x, cols, rows = load_split(features_dir, feature_set, split, index)
            if columns is not None and cols != columns:
                raise ValueError(f"{feature_set}: columns differ between splits")
            columns = cols
            self.parts[split] = (names, x, np.asarray([str(v) for v in meta["raw_label"][rows]], dtype=object), rows)
        self.columns = columns


def _fit_and_score(hyperparams, data, keep_train, seed=None):
    from models.gnn.gat.threshold import choose_threshold

    names_t, x_t, raw_t, _ = data.parts["train"]
    names_v, x_v, raw_v, _ = data.parts["valid"]
    names_s, x_s, raw_s, _ = data.parts["test"]
    ex_t, excluded = excluded_mask(raw_t, hyperparams)
    ex_v, _ = excluded_mask(raw_v, hyperparams)
    train_mask = keep_train & ~ex_t
    estimator, valid_scores, trials = fit_like_train_tabular(
        hyperparams, x_t[train_mask], raw_t[train_mask], x_v[~ex_v], raw_v[~ex_v], seed)
    criterion = getattr(getattr(hyperparams, "testing", None), "threshold_criterion", "f1")
    y_v = np.array([label != WHITE for label in raw_v[~ex_v]], dtype=int)
    threshold = choose_threshold(y_v, valid_scores, criterion)["chosen"]["threshold"]
    all_valid = estimator.predict_proba(x_v)[:, 1]
    test_scores = estimator.predict_proba(x_s)[:, 1]
    result = {"trials": trials, "threshold": float(threshold), "threshold_criterion": criterion,
              "excluded_families": excluded, "train_graphs": int(train_mask.sum()),
              "train_anomalies": int(np.sum([label != WHITE for label in raw_t[train_mask]])),
              "valid": metrics(raw_v, all_valid), "test": metrics(raw_s, test_scores)}
    return estimator, all_valid, test_scores, result


# ------------------------------------------------------------------------------------------- commands

def subsample(args):
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"{out} exists; choose a new output folder")
    meta = read_graph_meta(args.graph_meta, ["graph_id", "split", "raw_label", args.group_column])
    index = meta_lookup(meta)
    configs = [(Path(c).stem, config_of(c)) for c in args.configs]
    summary = {"fraction": args.fraction, "draws": args.draws, "draw_seed": args.draw_seed,
               "group_column": args.group_column, "graph_meta": str(args.graph_meta),
               "features_dir": str(args.features_dir), "model_seed": args.model_seed, "models": {},
               "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    out.mkdir(parents=True)
    data_cache = {}
    for name, hyperparams in configs:
        feature_set = getattr(hyperparams.training, "feature_set", "v1") or "v1"
        if feature_set not in data_cache:
            data_cache = {feature_set: Data(args.features_dir, feature_set, meta, index)}  # one set in memory
        data = data_cache[feature_set]
        groups, group_info = train_groups(meta, data.parts["train"][3], args.group_column, args.max_group_share)
        n_groups = groups.max() + 1
        entry = {"config": str(name), "feature_set": feature_set, "groups": group_info, "draws": []}
        for d in range(args.draws):
            rng = np.random.default_rng(args.draw_seed + d)
            chosen = rng.choice(n_groups, size=int(round(args.fraction * n_groups)), replace=False)
            keep = np.isin(groups, chosen)
            started = time.time()
            _, valid_scores, test_scores, result = _fit_and_score(hyperparams, data, keep, args.model_seed)
            target = out / name / f"draw_{d}"
            target.mkdir(parents=True)
            save_scores(target / "scores_valid.npz", data.parts["valid"][0], data.parts["valid"][2], valid_scores)
            save_scores(target / "scores_test.npz", data.parts["test"][0], data.parts["test"][2], test_scores)
            result.update({"draw": d, "groups_kept": int(len(chosen)), "seconds": round(time.time() - started, 1)})
            (target / "result.json").write_text(json.dumps(result, indent=2))
            entry["draws"].append({k: result[k] for k in ("draw", "groups_kept", "train_graphs", "train_anomalies",
                                                           "valid", "test", "seconds")})
            print(f"{name} draw {d}: valid AP {result['valid']['ap']:.4f}, test AP {result['test']['ap']:.4f}",
                  flush=True)
        for split in ("valid", "test"):
            for metric in ("ap", "roc_auc"):
                values = np.array([draw[split][metric] for draw in entry["draws"]])
                entry[f"{split}_{metric}"] = {"mean": float(values.mean()),
                                              "sd": float(values.std(ddof=1)) if len(values) > 1 else None,
                                              "min": float(values.min()), "max": float(values.max())}
        summary["models"][name] = entry
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    summary["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def full(args):
    """One fit on the whole training split into the config's own run directory (new directories only)."""
    from models.tabular.train_tabular import TabularModel

    hyperparams = config_of(args.config)
    run_dir = Path(args.run_dir) if args.run_dir else Path(hyperparams.training.checkpoint_dir) / hyperparams.meta.version
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} exists; tabular runs are never overwritten")
    meta = read_graph_meta(args.graph_meta, ["graph_id", "split", "raw_label"])
    feature_set = getattr(hyperparams.training, "feature_set", "v1") or "v1"
    data = Data(args.features_dir, feature_set, meta, meta_lookup(meta))
    keep = np.ones(len(data.parts["train"][0]), dtype=bool)
    estimator, valid_scores, test_scores, result = _fit_and_score(hyperparams, data, keep)
    run_dir.mkdir(parents=True)
    with open(run_dir / "model.pkl", "wb") as handle:
        pickle.dump(TabularModel(estimator, data.columns, False, feature_set), handle)
    save_scores(run_dir / "scores_valid.npz", data.parts["valid"][0], data.parts["valid"][2], valid_scores)
    save_scores(run_dir / "scores_test.npz", data.parts["test"][0], data.parts["test"][2], test_scores)
    result.update({"version": hyperparams.meta.version, "feature_set": feature_set, "seed": hyperparams.training.seed,
                   "source": "feature export (scripts/group_subsample_trees.py full)",
                   "features_dir": str(args.features_dir), "graph_meta": str(args.graph_meta),
                   "test_roc_auc": result["test"]["roc_auc"], "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    return run_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("subsample")
    s.add_argument("--graph-meta", required=True)
    s.add_argument("--features-dir", required=True)
    s.add_argument("--configs", nargs="+", required=True)
    s.add_argument("--group-column", default="louvain_id")
    s.add_argument("--fraction", type=float, default=0.8)
    s.add_argument("--draws", type=int, default=5)
    s.add_argument("--draw-seed", type=int, default=1000)
    s.add_argument("--model-seed", type=int, default=None, help="default: the config's training.seed")
    s.add_argument("--max-group-share", type=float, default=0.05)
    s.add_argument("--out", required=True)
    f = sub.add_parser("full")
    f.add_argument("--graph-meta", required=True)
    f.add_argument("--features-dir", required=True)
    f.add_argument("--config", required=True)
    f.add_argument("--run-dir", default=None,
                   help="write here instead of the config's run directory (identity check of a stored seed-42 model)")
    args = parser.parse_args(argv)
    if args.command == "subsample":
        if not 0 < args.fraction < 1:
            parser.error("--fraction must be in (0, 1)")
        subsample(args)
    else:
        print(full(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())

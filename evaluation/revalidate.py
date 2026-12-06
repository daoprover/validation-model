"""Re-validation harness of the paper run (plan §4, rules 1.4, 1.9, 1.10; C14, C16, C18-C20, C24, C27).

Works on STORED per-graph scores only: ``scores_valid.npz`` / ``scores_test.npz``
(keys names, labels, scores = P(anomaly)) next to each model. A missing file is an
error; nothing is ever re-scored and no dataset folder or graph cache is read
(C20). Years, clusters, white kinds and the no-overlap flag come from
``runs/graph_meta.parquet`` (columns of C21). Until that table exists, the *gate
mode* uses the labels stored with the scores, ``data/models/v7/test_year_med.npy``
(aligned to the graph order of GINE v_12_0's test scores) for era-neutral metrics
and ``data/models/v7/test_shared_with_train.npz`` for the no-overlap subset.

Scores: single models are evaluated on their raw scores; ensembles stack member
logits computed exactly as the published code, ``logit(clip(p, 1e-6, 1-1e-6))``
(C19, ``evaluation/ensemble.py:85-87``).

Stacker modes:
- ``legacy`` = ``evaluation/ensemble.py:172-181``: LogisticRegression(C=1,
  max_iter=1000); thresholds from StratifiedKFold(5, shuffle, random_state 42)
  out-of-fold validation scores (τ by max F0.5, τ_r = highest threshold with OOF
  recall 0.9, capped at τ); final fit on all validation, test scored once.
- ``group_oof``: the same, with folds from StratifiedGroupKFold over a cluster
  column (C16). One ``fold_id`` per validation graph is saved once and shared by
  every candidate; OOF validation scores and member logits are saved per model.

Usage (working directory = the main repository, dev worktree first on sys.path)::

    python /home/sempai/Projects/vm-dev/evaluation/revalidate.py gate --out reports/gate.json
    python /home/sempai/Projects/vm-dev/evaluation/revalidate.py evaluate --spec spec.json \\
        --out reports/results.json [--graph-meta runs/graph_meta.parquet] [--stacker group_oof]
"""

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

if __name__ == "__main__":  # dev worktree first, never the main repository's package
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import PredefinedSplit, StratifiedGroupKFold, StratifiedKFold, cross_val_predict

from evaluation import bootstrap as boot
from evaluation import metrics as M
from evaluation.families import WHITE, family_report
from models.gnn.gat.threshold import choose_threshold, threshold_for_recall

GRAPH_META = "runs/graph_meta.parquet"
TEST_YEARS = "data/models/v7/test_year_med.npy"
TEST_YEARS_ORDER = "data/models/v8/gine/v_12_0/scores_test.npz"
TEST_NO_OVERLAP = "data/models/v7/test_shared_with_train.npz"
ARTIFACTS = "/mnt/mydrive/validation-model/paper_run/revalidate"
CLIP = 1e-6
SPLITS = ("valid", "test")
# C21 column names of graph_meta (written by evaluation/graph_meta.py, W1).
META_ID, META_SPLIT, META_LABEL = "graph_id", "split", "raw_label"
META_YEAR, META_WHITE_KIND, META_NO_OVERLAP = "year_med", "white_kind", "no_overlap"


def _read_json(path):
    return json.loads(Path(path).read_text())


class MissingScores(FileNotFoundError):
    """A stored scores file the harness needs does not exist (it is never re-scored here)."""


# ---------------------------------------------------------------- loading


def load_scores(path, need_labels=True):
    path = Path(path)
    if not path.exists():
        raise MissingScores(f"{path} does not exist; queue an explicit scoring job (C20), the harness never re-scores")
    z = np.load(path, allow_pickle=False)
    if need_labels and "labels" not in z.files:
        raise ValueError(f"{path} has no labels")
    return {"names": z["names"].tolist(), "labels": z["labels"].tolist() if "labels" in z.files else None,
            "scores": np.asarray(z["scores"], dtype=np.float64), "path": str(path)}


def member_dir(member):
    """Run directory of an ensemble member, resolved exactly as ``evaluation.ensemble._run_dir``."""
    from evaluation.ensemble import _run_dir
    from models.gnn.gat.hyperparams import GatHyperParams

    return _run_dir(GatHyperParams(Path(member["hyperparams"])), member["kind"])


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


def load_graph_meta(path=GRAPH_META):
    """``{column: array}`` from graph_meta (.parquet via pyarrow, or an .npz with the same stem)."""
    path = Path(path)
    if path.suffix == ".parquet" and path.exists():
        try:
            import pyarrow.parquet as pq
        except ImportError as error:  # pragma: no cover - environment dependent
            alternative = path.with_suffix(".npz")
            if not alternative.exists():
                raise ImportError(f"{path} needs pyarrow (not installed) or {alternative}") from error
            path = alternative
        else:
            table = pq.read_table(path)
            return {name: np.asarray(table.column(name).to_pylist(), dtype=object) for name in table.column_names}
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=False)
    return {name: z[name] for name in z.files}


class SplitData:
    """Per-graph facts of one split, in the order of ``names`` (the stored score order)."""

    def __init__(self, split, names, raw_labels, year_med=None, no_overlap=None, white_kind=None, clusters=None,
                 sources=None):
        self.split, self.names, self.raw = split, list(names), list(raw_labels)
        self.y = np.array([label != WHITE for label in self.raw], dtype=int)
        self.families, self.categories = M.families(self.raw), M.categories(self.raw)
        self.year_med, self.no_overlap, self.white_kind = year_med, no_overlap, white_kind
        self.clusters, self.sources = dict(clusters or {}), sources
        self.era_bins = None if year_med is None else M.era_bins(year_med)

    def provenance(self):
        return {"graphs": len(self.names), "anomalies": int(self.y.sum()),
                "years": self.year_med is not None, "no_overlap": self.no_overlap is not None,
                "white_kind": self.white_kind is not None, "cluster_columns": sorted(self.clusters)}


def _by_name(names, keys, values, what):
    position = {k: i for i, k in enumerate(keys)}
    missing = [n for n in names if n not in position]
    if missing:
        raise KeyError(f"{what}: {len(missing)} graphs missing, e.g. {missing[:3]}")
    return np.asarray(values)[[position[n] for n in names]]


def split_data(split, names, raw_labels, meta=None, cluster_columns=()):
    """Join per-graph facts by name: from graph_meta if given, else the gate-mode fallbacks."""
    if meta is not None:
        ids = [str(v) for v in meta[META_ID]]
        labels = _by_name(names, ids, meta[META_LABEL], "graph_meta raw_label")
        bad = [n for n, a, b in zip(names, labels, raw_labels) if str(a) != str(b)]
        if bad:
            raise ValueError(f"graph_meta raw_label disagrees with stored labels for {len(bad)} graphs, e.g. {bad[:3]}")
        column = lambda c: _by_name(names, ids, meta[c], f"graph_meta {c}") if c in meta else None  # noqa: E731
        year = column(META_YEAR)
        no_overlap = column(META_NO_OVERLAP)
        if no_overlap is not None:
            no_overlap = no_overlap.astype(object)
            no_overlap = None if all(v is None for v in no_overlap) else np.array([bool(v) for v in no_overlap])
        return SplitData(split, names, raw_labels,
                         None if year is None else year.astype(np.float64), no_overlap,
                         column(META_WHITE_KIND),
                         {c: column(c) for c in cluster_columns if c in meta},
                         column("source_set"))
    year = no_overlap = None
    if split == "test":
        order = load_scores(TEST_YEARS_ORDER)["names"]
        years = np.load(TEST_YEARS)
        if len(years) != len(order):
            raise ValueError(f"{TEST_YEARS} and {TEST_YEARS_ORDER} differ in length")
        year = _by_name(names, order, years, TEST_YEARS).astype(np.float64)
        z = np.load(TEST_NO_OVERLAP, allow_pickle=False)
        no_overlap = _by_name(names, z["names"].tolist(), z["shared"], TEST_NO_OVERLAP) == 0
    return SplitData(split, names, raw_labels, year, no_overlap)


# ---------------------------------------------------------------- stacker


def make_fold_ids(y, groups, n_splits=5, seed=42):
    """One fold id per validation graph: StratifiedGroupKFold over ``groups`` (no group is split)."""
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_id = np.full(len(y), -1, dtype=np.int64)
    for k, (_, held) in enumerate(folds.split(np.zeros(len(y)), y, boot.dense_clusters(groups))):
        fold_id[held] = k
    return fold_id


def fold_ids_for(names, y, groups, path, n_splits=5, seed=42, cluster_column=None):
    """Load the shared fold ids from ``path`` (checking the graph list) or make and save them once."""
    path = Path(path)
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if z["names"].tolist() != list(names):
            raise ValueError(f"{path}: fold ids were made for a different validation graph list")
        return z["fold_id"]
    fold_id = make_fold_ids(y, groups, n_splits, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, names=np.array(names), fold_id=fold_id, groups=np.asarray(groups).astype(str),
             cluster_column=str(cluster_column), seed=seed, n_splits=n_splits)
    return fold_id


def stack(x_valid, y_valid, x_test, mode="legacy", fold_id=None, criterion="f0.5", review_recall=0.9):
    """Fit the stacker and thresholds; ``legacy`` reproduces ``evaluation/ensemble.py:172-181`` exactly."""
    stacker = LogisticRegression(C=1.0, max_iter=1000)
    if mode == "legacy":
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    elif mode == "group_oof":
        if fold_id is None:
            raise ValueError("group_oof needs fold ids")
        folds = PredefinedSplit(np.asarray(fold_id))
    else:
        raise ValueError("mode must be 'legacy' or 'group_oof'")
    oof = cross_val_predict(stacker, x_valid, y_valid, cv=folds, method="predict_proba")[:, 1]
    threshold = choose_threshold(y_valid, oof, criterion)["chosen"]["threshold"]
    review = None
    if review_recall is not None:
        review = min(threshold_for_recall(y_valid, oof, review_recall)["threshold"], threshold)
    stacker.fit(x_valid, y_valid)
    return {"mode": mode, "oof": oof, "test": stacker.predict_proba(x_test)[:, 1], "threshold": float(threshold),
            "review_threshold": None if review is None else float(review),
            "coef": stacker.coef_[0].tolist(), "intercept": float(stacker.intercept_[0]), "stacker": stacker}


# ---------------------------------------------------------------- models


class Model:
    """Validation and test scores of one model plus its thresholds (``valid`` = OOF scores for ensembles)."""

    def __init__(self, model_id, kind, valid, test, names, labels, threshold, review_threshold, info):
        self.id, self.kind = model_id, kind
        self.scores = {"valid": valid, "test": test}
        self.names, self.labels = names, labels
        self.threshold, self.review_threshold, self.info = threshold, review_threshold, info


def single_model(spec, criterion="f0.5", review_recall=0.9):
    """Raw scores of one network or tree model (C19); thresholds chosen on its raw validation scores."""
    directory = Path(spec["dir"]) if "dir" in spec else member_dir(
        {"hyperparams": spec["hyperparams"], "kind": spec.get("member_kind", "gnn")})
    data = {split: load_scores(directory / f"scores_{split}.npz") for split in SPLITS}
    y_valid = np.array([label != WHITE for label in data["valid"]["labels"]], dtype=int)
    threshold = choose_threshold(y_valid, data["valid"]["scores"], criterion)["chosen"]["threshold"]
    review = (min(threshold_for_recall(y_valid, data["valid"]["scores"], review_recall)["threshold"], threshold)
              if review_recall is not None else None)
    return Model(spec["id"], "single", data["valid"]["scores"], data["test"]["scores"],
                 {s: data[s]["names"] for s in SPLITS}, {s: data[s]["labels"] for s in SPLITS},
                 float(threshold), review, {"dir": str(directory), "files": [data[s]["path"] for s in SPLITS],
                                            "scores": "raw"})


def ensemble_members(config):
    """``(member names, {split: logit matrix}, {split: names}, {split: labels}, files)`` from stored member scores."""
    columns, names, labels, files = {s: [] for s in SPLITS}, {}, {}, []
    for member in config["members"]:
        directory = member_dir(member)
        for split in SPLITS:
            data = load_scores(directory / f"scores_{split}.npz")
            if split not in names:
                names[split], labels[split] = data["names"], data["labels"]
            elif data["names"] != names[split] or data["labels"] != labels[split]:
                raise ValueError(f"{member['name']} scored a different {split} graph list")
            columns[split].append(logit(data["scores"]))
            files.append(data["path"])
    return ([m["name"] for m in config["members"]], {s: np.stack(columns[s], axis=1) for s in SPLITS},
            names, labels, files)


def ensemble_model(spec, mode="legacy", fold_id=None, criterion=None, review_recall="config", artifacts=None):
    config = _read_json(spec["config"])
    criterion = criterion or config.get("threshold_criterion", "f0.5")
    review_recall = config.get("review_recall") if review_recall == "config" else review_recall
    member_names, x, names, labels, files = ensemble_members(config)
    y = {s: np.array([label != WHITE for label in labels[s]], dtype=int) for s in SPLITS}
    fit = stack(x["valid"], y["valid"], x["test"], mode, fold_id, criterion, review_recall)
    info = {"config": spec["config"], "version": config["version"], "members": member_names, "files": files,
            "stacker": {k: fit[k] for k in ("mode", "threshold", "review_threshold", "intercept")},
            "weights": dict(zip(member_names, [round(c, 4) for c in fit["coef"]])), "coef": fit["coef"],
            "criterion": criterion, "review_recall": review_recall, "scores": f"logit(clip(p, {CLIP}))"}
    if artifacts is not None:
        path = Path(artifacts) / "oof" / f"{spec['id']}_{mode}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, member_names=np.array(member_names), names_valid=np.array(names["valid"]),
                 names_test=np.array(names["test"]), logits_valid=x["valid"], logits_test=x["test"], oof=fit["oof"],
                 test=fit["test"], fold_id=np.full(len(y["valid"]), -1) if fold_id is None else fold_id,
                 coef=np.array(fit["coef"]), intercept=fit["intercept"], threshold=fit["threshold"],
                 review_threshold=-1.0 if fit["review_threshold"] is None else fit["review_threshold"])
        info["artifact"] = str(path)
    return Model(spec["id"], "ensemble", fit["oof"], fit["test"], names, labels, fit["threshold"],
                 fit["review_threshold"], info)


# ---------------------------------------------------------------- metrics


def point_metrics(data, scores, threshold, review_threshold=None, dominant=("Cerber", "Locky"), min_family_count=10):
    """Every rule-1.9 metric of one model on one split (``data`` = SplitData in the score order)."""
    y, s = data.y, np.asarray(scores, dtype=np.float64)
    at = M.rates_at(y, s, threshold)
    report = family_report(data.raw, s, threshold, tuple(dominant), min_family_count)
    out = {"graphs": len(y), "anomalies": int(y.sum()),
           "ap": M.ap(y, s), "roc_auc": M.roc_auc(y, s), "precision_at_recall": M.precision_at_recall(y, s),
           "at_threshold": at, "recall_at_false_alarm_rate": M.recall_at_false_alarm_rates(y, s),
           "anomalies_at_300_false_alarms": M.anomalies_at_false_alarms(y, s, 300),
           "ap_without_dominant": report["ap_without_dominant"], "dominant": list(dominant),
           "macro_family_ap": report["macro_ap"], "macro_family_recall": report["macro_recall"],
           "macro_families": len(report["macro_families"]), "per_family": report["per_family"],
           "per_category": M.by_group(y, s, threshold, data.categories),
           "brier": M.brier(y, s), "calibration": M.calibration_table(y, s),
           "precision_at_base_rate": {"flag": M.precision_at_base_rate(at["recall"], at["false_alarm_rate"])}}
    if data.era_bins is not None:
        out["era_neutral"] = M.era_neutral(y, s, data.era_bins)
        out["recall_by_year"] = M.recall_by_year(y, s, threshold, data.year_med)
        out["ap_by_year"] = M.ap_by_year(y, s, data.year_med)
        white = y == 0
        years = np.asarray(data.year_med, dtype=np.float64)
        ok = white & ~np.isnan(years)
        out["score_year_correlation_whites"] = (float(np.corrcoef(s[ok], years[ok])[0, 1])
                                                if ok.sum() > 2 else None)
    if data.no_overlap is not None:
        mask = np.asarray(data.no_overlap, dtype=bool)
        out["no_overlap"] = {"graphs": int(mask.sum()), "anomalies": int(y[mask].sum()), "ap": M.ap(y[mask], s[mask]),
                             "roc_auc": M.roc_auc(y[mask], s[mask]), "ap_overlap": M.ap(y[~mask], s[~mask])}
    if data.white_kind is not None:
        out["white_kind_false_alarms"] = M.white_kind_false_alarms(y, s, threshold, data.white_kind)
    if review_threshold is not None:
        band = M.review_band(data.raw, s, threshold, review_threshold)
        out["review_band"] = band
        both = M.rates_at(y, s, review_threshold)
        review_tier = band["tiers"]["review"]
        whites = max(int((y == 0).sum()), 1)
        anomalies = max(int(y.sum()), 1)
        out["precision_at_base_rate"]["flag_or_review"] = M.precision_at_base_rate(both["recall"],
                                                                                   both["false_alarm_rate"])
        out["precision_at_base_rate"]["review_only"] = M.precision_at_base_rate(
            review_tier["anomalies"] / anomalies, review_tier["whites"] / whites)
    return out


def bootstrap_metrics(data, thresholds, dominant=("Cerber", "Locky"), min_family_count=10, macro=False):
    """``{name: f(scores, w)}`` for the shared-draw bootstrap; threshold metrics use each model's fixed τ."""
    y = data.y
    keep_dominant = (y == 0) | ~np.isin(data.families, list(dominant))
    out = {"ap": lambda s, w: M.ap(y, s, w), "roc_auc": lambda s, w: M.roc_auc(y, s, w),
           "ap_without_dominant": lambda s, w: M.ap(y[keep_dominant], s[keep_dominant], w[keep_dominant])}
    if data.era_bins is not None:
        out["era_neutral_ap"] = lambda s, w: M.ap(y, s, M.era_weights(y, data.era_bins, w))
        out["era_neutral_roc_auc"] = lambda s, w: M.roc_auc(y, s, M.era_weights(y, data.era_bins, w))
    if data.no_overlap is not None:
        mask = np.asarray(data.no_overlap, dtype=bool)
        out["no_overlap_ap"] = lambda s, w: M.ap(y[mask], s[mask], w[mask])
    if macro:
        keep = M.large_families(y, data.families, min_family_count)
        out["macro_family_ap"] = lambda s, w: M.macro_family_ap(y, s, data.families, w=w, keep=keep)
    if thresholds is not None:
        out["recall_at_threshold"] = lambda s, w, _t=thresholds: M.rates_at(y, s, _t[id(s)], w)["recall"]
        out["precision_at_threshold"] = lambda s, w, _t=thresholds: M.rates_at(y, s, _t[id(s)], w)["precision"]
    return out


DOMINATED_SHARE = 0.15  # a cluster holding more than this share of the split labels the interval (C16)


def run_bootstrap(data, models, split, kind, draws_path, n_boot, seed, pairs, macro=False, cluster_column=None):
    scores = {m.id: np.asarray(m.scores[split], dtype=np.float64) for m in models}
    thresholds = {id(scores[m.id]): m.threshold for m in models} if split == "test" else None
    cluster = data.clusters.get(cluster_column) if kind == "cluster" else None
    if kind == "cluster" and cluster is None:
        return None
    draws = boot.draws_for(len(data.y), kind, draws_path, n_boot, seed, cluster, data.names)
    functions = bootstrap_metrics(data, thresholds, macro=macro)
    distributions = boot.run(scores, functions, draws)
    point = {m: {name: f(s, np.ones(len(s))) for name, f in functions.items()} for m, s in scores.items()}
    out = boot.summarize(distributions, point, [p for p in pairs if p[0] in scores and p[1] in scores])
    out["kind"], out["split"], out["draws"], out["seed"] = kind, split, len(draws), draws.seed
    out["draws_file"] = None if draws_path is None else str(draws_path)
    if cluster is not None:
        out["cluster_column"] = cluster_column
        out["clusters"] = boot.cluster_summary(cluster)
        if out["clusters"]["largest_share"] > DOMINATED_SHARE:
            out["label"] = "dominated by one cluster"
    return out


# ---------------------------------------------------------------- provenance and output


def provenance():
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "evaluation"],
                                    capture_output=True, text=True).stdout.strip())
    except OSError:  # pragma: no cover
        commit, dirty = None, None
    return {"code": str(root), "commit": commit, "evaluation_dirty": dirty, "cwd": str(Path.cwd()),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "python": sys.version.split()[0]}


def _flatten(prefix, value, rows):
    if isinstance(value, dict):
        for key, item in value.items():
            _flatten(f"{prefix}.{key}" if prefix else str(key), item, rows)
    elif isinstance(value, (int, float, np.floating, np.integer)) and not isinstance(value, bool):
        rows.append((prefix, float(value)))


def write_csv(path, header, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


# ---------------------------------------------------------------- evaluate


def evaluate(spec, out, graph_meta=None, stacker="legacy", cluster_column=None, n_boot=boot.N_BOOT,
             seed=boot.SEED, artifacts=ARTIFACTS, macro=False, logger=print, sensitivity_columns=()):
    """Score every model of ``spec`` (stored scores only), bootstrap, write results.json + CSVs.

    ``cluster_column`` (default unit: ``louvain_id``, C16 as updated) gives the group-OOF folds and the
    primary cluster bootstrap; every column in ``sensitivity_columns`` (e.g. ``component_id``) gets its
    own cluster bootstrap on the same models, labelled "dominated by one cluster" when its largest cluster
    holds more than ``DOMINATED_SHARE`` of the split.
    """
    meta = load_graph_meta(graph_meta) if graph_meta else None
    columns = [c for c in [cluster_column, *sensitivity_columns] if c]
    if stacker == "group_oof" and (meta is None or not cluster_column):
        raise ValueError("group_oof needs graph_meta and a cluster column (C16)")
    artifacts = Path(artifacts) if artifacts else None
    pairs = [tuple(p) for p in spec.get("pairs", [])]
    criterion, review_recall = spec.get("criterion", "f0.5"), spec.get("review_recall", 0.9)
    dominant, min_family = tuple(spec.get("dominant", ("Cerber", "Locky"))), spec.get("min_family_count", 10)

    models, fold_id, data = [], None, {}
    for entry in spec["models"]:
        if entry.get("kind", "single") == "single":
            model = single_model(entry, criterion, review_recall)
        else:
            if stacker == "group_oof" and fold_id is None:
                config = _read_json(entry["config"])
                _, _, names, labels, _ = ensemble_members(config)
                valid = split_data("valid", names["valid"], labels["valid"], meta, columns)
                if cluster_column not in valid.clusters:
                    raise KeyError(f"graph_meta has no column {cluster_column!r}")
                fold_id = fold_ids_for(valid.names, valid.y, valid.clusters[cluster_column],
                                       artifacts / f"fold_ids_{cluster_column}.npz",
                                       cluster_column=cluster_column)
            model = ensemble_model(entry, stacker, fold_id, None, "config", artifacts)
        for split in SPLITS:
            if split not in data:
                data[split] = split_data(split, model.names[split], model.labels[split], meta, columns)
            elif model.names[split] != data[split].names:
                raise ValueError(f"{model.id}: {split} graph order differs from the first model")
        models.append(model)
        logger(f"loaded {model.id} ({model.kind})")

    results = {"protocol": {"stacker": stacker, "cluster_column": cluster_column,
                            "sensitivity_columns": list(sensitivity_columns), "criterion": criterion,
                            "review_recall": review_recall, "clip": CLIP, "graph_meta": graph_meta if meta else None,
                            "gate_mode_fallbacks": meta is None, "n_boot": n_boot, "seed": seed,
                            "false_alarm_rates": M.FALSE_ALARM_RATES, "base_rates": M.BASE_RATES},
               "provenance": provenance(), "splits": {s: data[s].provenance() for s in SPLITS}, "models": {}}
    rows = []
    for model in models:
        entry = {"kind": model.kind, "threshold": model.threshold, "review_threshold": model.review_threshold,
                 "info": {k: v for k, v in model.info.items() if k != "coef"}}
        for split in SPLITS:
            label = "valid_oof" if (model.kind == "ensemble" and split == "valid") else split
            entry[label] = point_metrics(data[split], model.scores[split], model.threshold, model.review_threshold,
                                         dominant, min_family)
            flat = []
            _flatten("", {k: v for k, v in entry[label].items() if k not in ("per_family",)}, flat)
            rows += [(model.id, label, key, value) for key, value in flat]
        results["models"][model.id] = entry

    results["bootstrap"] = {}
    for split in SPLITS:
        if split == "valid" and stacker != "group_oof":
            continue
        scopes = [("iid", None, "iid")] + [("cluster", c, "primary" if c == cluster_column else "sensitivity")
                                          for c in columns]
        for kind, column, role in scopes:
            name = f"{split}_iid" if kind == "iid" else f"{split}_cluster_{column}"
            path = None if artifacts is None else artifacts / f"draws_{name}_{seed}.npz"
            done = run_bootstrap(data[split], models, split, kind, path, n_boot, seed, pairs, macro, column)
            if done is not None:
                done["role"] = role
                results["bootstrap"][name] = done
                logger(f"bootstrap {name} ({role}): {n_boot} draws")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1, default=_json_default))
    write_csv(out.with_name(out.stem + "_metrics.csv"), ["model", "split", "metric", "value"], rows)
    brows = []
    for scope, summary in results["bootstrap"].items():
        for model, by_metric in summary["models"].items():
            brows += [(scope, model, name, v["point"], v["mean"], v["lo"], v["hi"]) for name, v in by_metric.items()]
        for pair, by_metric in summary["differences"].items():
            brows += [(scope, pair, name, v["point"], v["mean"], v["lo"], v["hi"]) for name, v in by_metric.items()]
    write_csv(out.with_name(out.stem + "_bootstrap.csv"), ["scope", "model_or_pair", "metric", "point", "mean", "lo", "hi"],
              brows)
    return results


# ---------------------------------------------------------------- gate (§4.3, C18)

SUMMARY_V8 = "data/models/v8/summary_v8.json"
GATE_MODELS = [
    {"id": "e_8_1", "kind": "ensemble", "config": "models/ensemble/ensemble_v8_nc_replace.json",
     "summary_key": "e_8_1 = nc replace typed",
     "paper": {"ap": "0.862", "roc_auc": "0.955", "flagged_anomalies": "3859", "false_alarms": "332",
               "era_neutral_ap": "0.845", "ap_without_dominant": "0.738", "macro_family_ap": "0.21"}},
    {"id": "e_6_1", "kind": "ensemble", "config": "models/ensemble/ensemble_v7_f4a.json", "summary_key": None,
     "paper": {"ap": "0.836", "roc_auc": "0.946", "era_neutral_ap": "0.813"}},
    {"id": "e_7_0", "kind": "ensemble", "config": "models/ensemble/ensemble_v7_f5.json",
     "summary_key": "e_7_0 (best so far)", "paper": {"ap": "0.848", "roc_auc": "0.950"}},
    {"id": "gine_v_12_0", "kind": "single", "hyperparams": "models/gnn/gine/hyperparams_v8_nc.json",
     "member_kind": "gnn", "summary_key": "gine + node chain (v_12_0)",
     "paper": {"ap": "0.847", "roc_auc": "0.949", "era_neutral_ap": "0.831", "no_overlap_ap": "0.855"}},
]
GATE_CHECKS = ("ap", "roc_auc", "flagged_anomalies", "false_alarms", "era_neutral_ap", "no_overlap_ap",
               "ap_without_dominant", "macro_family_ap")
TOLERANCE = 1e-6


def _gate_recomputed(metrics):
    return {"ap": metrics["ap"], "roc_auc": metrics["roc_auc"],
            "flagged_anomalies": metrics["at_threshold"]["true_positives"],
            "false_alarms": metrics["at_threshold"]["false_positives"],
            "era_neutral_ap": metrics.get("era_neutral", {}).get("average_precision"),
            "no_overlap_ap": metrics.get("no_overlap", {}).get("ap"),
            "ap_without_dominant": metrics["ap_without_dominant"], "macro_family_ap": metrics["macro_family_ap"]}


def _stored(entry, summary):
    """Values stored by the original runs: result.json (ensembles) and summary_v8.json (no-overlap, GNNs)."""
    stored = {}
    if entry["kind"] == "ensemble":
        config = _read_json(entry["config"])
        result = _read_json(Path(config["output_dir"]) / config["version"] / "result.json")
        test = result["stacked"]["test"]
        stored = {"ap": test["average_precision"], "roc_auc": test["roc_auc"],
                  "flagged_anomalies": test["at_threshold"]["true_positives"],
                  "false_alarms": test["at_threshold"]["false_positives"],
                  "era_neutral_ap": test.get("time_matched", {}).get("average_precision"),
                  "ap_without_dominant": result["test_families"]["ap_without_dominant"],
                  "macro_family_ap": result["test_families"]["macro_ap"],
                  "threshold": result["threshold"],
                  "review_threshold": result.get("review_band", {}).get("test", {}).get("review_threshold"),
                  "valid_oof_ap": result["stacked"]["valid_cv"]["average_precision"]}
        key = entry.get("summary_key")
        if key and key in summary.get("ensemble", {}):
            stored["no_overlap_ap"] = summary["ensemble"][key]["ap_no_overlap"]
    else:
        row = summary["gnn"][entry["summary_key"]]
        stored = {"ap": row["ap"], "roc_auc": row["auc"], "era_neutral_ap": row["tm_ap"],
                  "no_overlap_ap": row["ap_no_overlap"]}
    return stored


def _check(paper, stored, recomputed):
    row = {"paper": paper, "stored": stored, "recomputed": recomputed}
    if recomputed is None or (isinstance(recomputed, float) and math.isnan(recomputed)):
        row["status"] = "NOT COMPUTED"
        return row
    reasons = []
    if stored is not None and abs(float(recomputed) - float(stored)) > TOLERANCE:
        reasons.append(f"differs from stored by {float(recomputed) - float(stored):+.2e}")
    if paper is not None:
        decimals = len(paper.split(".")[1]) if "." in paper else 0
        if round(float(recomputed), decimals) != round(float(paper), decimals):
            reasons.append(f"rounds to {round(float(recomputed), decimals)} not {paper}")
    row["status"] = "FAIL" if reasons else "PASS"
    if reasons:
        row["reason"] = "; ".join(reasons)
    if stored is None and paper is None:
        row["status"] = "REPORTED"
    return row


def gate(out="reports/gate.json", logger=print):
    """Acceptance gate: the harness itself reproduces the published numbers from stored files (legacy protocol)."""
    summary = _read_json(SUMMARY_V8)
    result = {"protocol": "legacy (StratifiedKFold 5, shuffle, random_state 42; clip 1e-6 for ensembles; raw scores "
                          "for single models); gate-mode fallbacks for years and no-overlap",
              "tolerance_vs_stored": TOLERANCE, "provenance": provenance(), "models": {}, "verdict": "PASS"}
    for entry in GATE_MODELS:
        if entry["kind"] == "ensemble":
            model = ensemble_model(entry, "legacy")
        else:
            model = single_model(entry)
        test = split_data("test", model.names["test"], model.labels["test"])
        metrics = point_metrics(test, model.scores["test"], model.threshold, model.review_threshold)
        recomputed, stored = _gate_recomputed(metrics), _stored(entry, summary)
        checks = {}
        for name in GATE_CHECKS:
            paper = entry["paper"].get(name)
            if paper is None and name not in stored and recomputed[name] is None:
                continue
            checks[name] = _check(paper, stored.get(name), recomputed[name])
        extra = {}
        if entry["kind"] == "ensemble":
            config = _read_json(entry["config"])
            stored_file = load_scores(Path(config["output_dir"]) / config["version"] / "scores_test.npz", need_labels=False)
            order = {n: i for i, n in enumerate(model.names["test"])}
            refit = model.scores["test"][[order[n] for n in stored_file["names"]]]
            extra = {"max_abs_diff_refit_vs_stored_test_scores": float(np.abs(refit - stored_file["scores"]).max()),
                     "threshold": _check(None, stored["threshold"], model.threshold),
                     "review_threshold": _check(None, stored["review_threshold"], model.review_threshold),
                     "valid_oof_ap": _check(None, stored["valid_oof_ap"], M.ap(
                         np.array([label != WHITE for label in model.labels["valid"]], dtype=int), model.scores["valid"])),
                     "weights": model.info["weights"]}
            if extra["max_abs_diff_refit_vs_stored_test_scores"] > TOLERANCE:
                extra["status"] = "FAIL"
        failed = [n for n, c in {**checks, **{k: v for k, v in extra.items() if isinstance(v, dict) and "status" in v}}.items()
                  if c["status"] == "FAIL"] + (["scores"] if extra.get("status") == "FAIL" else [])
        result["models"][entry["id"]] = {"kind": entry["kind"], "checks": checks, "extra": extra,
                                         "status": "FAIL" if failed else "PASS"}
        if failed:
            result["verdict"] = "FAIL"
        logger(f"{entry['id']}: {'FAIL ' + str(failed) if failed else 'PASS'}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, default=_json_default))
    rows = [(model_id, name, c["paper"], c["stored"], c["recomputed"], c["status"], c.get("reason", ""))
            for model_id, entry in result["models"].items() for name, c in entry["checks"].items()]
    write_csv(out.with_suffix(".csv"), ["model", "metric", "paper", "stored", "recomputed", "status", "reason"], rows)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("gate", help="acceptance gate (legacy protocol) -> reports/gate.json")
    g.add_argument("--out", default="reports/gate.json")
    e = sub.add_parser("evaluate", help="all rule-1.9 metrics and bootstraps for the models of a spec JSON")
    e.add_argument("--spec", required=True)
    e.add_argument("--out", default="reports/results.json")
    e.add_argument("--graph-meta", default=None, help=f"e.g. {GRAPH_META}; omitted = gate-mode fallbacks")
    e.add_argument("--stacker", choices=("legacy", "group_oof"), default="legacy")
    e.add_argument("--cluster-column", default=None,
                   help="graph_meta cluster column for group-OOF folds and the primary cluster bootstrap "
                        "(default unit per C16: louvain_id)")
    e.add_argument("--sensitivity-columns", nargs="*", default=[],
                   help="further cluster columns bootstrapped as sensitivity, e.g. component_id")
    e.add_argument("--n-boot", type=int, default=boot.N_BOOT)
    e.add_argument("--seed", type=int, default=boot.SEED)
    e.add_argument("--artifacts", default=ARTIFACTS, help="draws, fold ids, OOF scores and logits (C40: large files)")
    e.add_argument("--macro", action="store_true", help="also bootstrap macro family AP (slow)")
    args = parser.parse_args(argv)
    if args.command == "gate":
        result = gate(args.out)
        print(f"gate verdict: {result['verdict']}")
        return 0 if result["verdict"] == "PASS" else 2
    spec = _read_json(args.spec)
    evaluate(spec, args.out, args.graph_meta, args.stacker, args.cluster_column, args.n_boot, args.seed,
             args.artifacts, args.macro, sensitivity_columns=args.sensitivity_columns)
    return 0


if __name__ == "__main__":
    sys.exit(main())

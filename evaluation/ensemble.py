"""Stacked ensemble of trained models (GNNs and the tabular baseline).

Every member scores the validation and test graphs (P(anomaly); cached as
``scores_<split>.npz`` next to its weights). A logistic regression on the
members' logits is fitted on validation only. The decision threshold comes
from 5-fold cross-validated predictions on validation (so it is not tuned on
the stacker's own training fit), with the configured criterion (``f1`` or
``f0.5``, which favours precision). The test set is scored once, at the end.

Review band (optional ``review_recall``, e.g. 0.9): a second, lower threshold
chosen on the same cross-validated validation scores so that flagged plus
review graphs reach that recall. Every test graph gets a tier: ``flag`` (score
at or above the decision threshold), ``review`` (between the two thresholds,
for an analyst) or ``clear``. Only ``flag`` counts as a detection in the
headline metrics; ``result["review_band"]`` reports the band separately.

Config (JSON)::

    {"version": "e_1_0", "output_dir": "./data/models/v3/ensemble", "threshold_criterion": "f0.5",
     "review_recall": 0.9, "dominant_families": ["Cerber", "Locky"], "min_family_count": 10,
     "members": [{"name": "sage_ae", "kind": "gnn", "hyperparams": "models/gnn/encoder/hyperparams_v3.json"},
                 {"name": "tabular", "kind": "tabular", "hyperparams": "models/tabular/hyperparams_v3.json"}]}
"""

import json
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from evaluation.families import WHITE, category_of, family_report, format_report
from evaluation.time_match import time_matched_metrics
from models.gnn.gat.threshold import _rates, choose_threshold, threshold_for_recall

SPLITS = ("valid", "test")


def _run_dir(hyperparams, kind):
    if kind == "tabular":
        return Path(hyperparams.training.checkpoint_dir) / hyperparams.meta.version
    return Path(hyperparams.testing.model_path).parent


def member_scores(member, split, logger):
    """``(graph names, raw labels, P(anomaly))`` of one member on ``split`` (cached next to its weights)."""
    from models.gnn.gat.hyperparams import GatHyperParams

    hyperparams = GatHyperParams(Path(member["hyperparams"]))
    cached = _run_dir(hyperparams, member["kind"]) / f"scores_{split}.npz"
    if cached.exists():
        stored = np.load(cached, allow_pickle=False)
        return list(stored["names"]), list(stored["labels"]), stored["scores"]
    directory = getattr(hyperparams.dataset, split)
    if member["kind"] == "gnn":
        from models.gnn.gat.test_gat import TestGAT

        tester = TestGAT(hyperparams, logger, directory=directory, check_leakage=False)
        _, probs = tester.scores(tester.loader)
        anomaly_id = int(tester.label_encoder.transform(["anomaly"])[0])
        dataset = tester.loader.dataset
        scores = probs[:, anomaly_id]
    elif member["kind"] == "tabular":
        from sklearn.preprocessing import LabelEncoder

        from models.gnn.gat.train_gat import cached_dataset, graph_cache
        from models.tabular.features import feature_table

        with open(_run_dir(hyperparams, "tabular") / "model.pkl", "rb") as handle:
            model = pickle.load(handle)
        encoder = LabelEncoder().fit(["anomaly", "white"])
        dataset = cached_dataset(hyperparams, directory, encoder, logger, graph_cache(hyperparams, logger))
        scores = model.scores(feature_table(dataset, logger=logger, feature_set=getattr(model, "feature_set", "v1")))
    else:
        raise ValueError(f"Unknown member kind {member['kind']!r}")
    names = [key[0] for key in dataset.keys]
    labels = list(dataset.raw_labels)
    np.savez(cached, names=np.array(names), labels=np.array(labels), scores=np.asarray(scores, dtype=np.float64))
    return names, labels, np.asarray(scores, dtype=np.float64)


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def precision_at_recall(y, scores, levels=(0.3, 0.5, 0.7, 0.9)):
    precision, recall, _ = precision_recall_curve(y, scores)
    return {f"precision_at_recall_{level}": float(precision[recall >= level].max()) for level in levels}


def summary(y, scores, threshold, years=None):
    result = {"roc_auc": float(roc_auc_score(y, scores)),
              "average_precision": float(average_precision_score(y, scores)),
              **precision_at_recall(y, scores), "at_threshold": _rates(y, scores, threshold)}
    if years is not None:
        result["time_matched"] = time_matched_metrics(y, scores, years)
    return result


TIERS = ("flag", "review", "clear")


def tiers(scores, threshold, review_threshold):
    """``flag`` / ``review`` / ``clear`` for every score (``review_threshold`` <= ``threshold``)."""
    scores = np.asarray(scores, dtype=float)
    return np.where(scores >= threshold, "flag", np.where(scores >= review_threshold, "review", "clear"))


def review_band(labels, scores, threshold, review_threshold):
    """What each tier holds: graphs, anomalies, whites; recall of flag and flag+review, per category too."""
    tier = tiers(scores, threshold, review_threshold)
    anomaly = np.array([label != WHITE for label in labels])
    whites = max(int((~anomaly).sum()), 1)
    band = {"threshold": float(threshold), "review_threshold": float(review_threshold), "tiers": {}}
    for name in TIERS:
        member = tier == name
        band["tiers"][name] = {"graphs": int(member.sum()), "anomalies": int((member & anomaly).sum()),
                               "whites": int((member & ~anomaly).sum()),
                               "anomaly_share": float(anomaly[member].mean()) if member.any() else float("nan"),
                               "share_of_whites": float((member & ~anomaly).sum() / whites)}
    caught = tier != "clear"
    band["recall_flag"] = float((tier[anomaly] == "flag").mean()) if anomaly.any() else float("nan")
    band["recall_flag_or_review"] = float(caught[anomaly].mean()) if anomaly.any() else float("nan")
    categories = np.array([category_of(label) if label != WHITE else WHITE for label in labels])
    band["by_category"] = {
        category: {"n": int((categories == category).sum()),
                   "recall_flag": float((tier[categories == category] == "flag").mean()),
                   "recall_flag_or_review": float(caught[categories == category].mean())}
        for category in sorted(set(categories[anomaly]))}
    return band


def split_years(config, split, names, logger):
    """Median transaction year of every graph of ``split`` (for time-matched metrics), in ``names`` order."""
    from sklearn.preprocessing import LabelEncoder

    from models.gnn.gat.hyperparams import GatHyperParams
    from models.gnn.gat.train_gat import cached_dataset, graph_cache
    from models.tabular.features import feature_table

    hyperparams = GatHyperParams(Path(config["members"][0]["hyperparams"]))
    dataset = cached_dataset(hyperparams, getattr(hyperparams.dataset, split), LabelEncoder().fit(["anomaly", "white"]),
                             logger, graph_cache(hyperparams, logger))
    by_name = {key[0]: row.get("year_med", np.nan) for key, row in zip(dataset.keys, feature_table(dataset, logger=logger))}
    return np.array([by_name.get(name, np.nan) for name in names], dtype=np.float64)


def run_ensemble(config, logger):
    criterion = config.get("threshold_criterion", "f0.5")
    run_dir = Path(config["output_dir"]) / config["version"]
    if (run_dir / "result.json").exists():
        raise FileExistsError(f"{run_dir} already holds an ensemble; change version")
    run_dir.mkdir(parents=True, exist_ok=True)

    names, labels, columns = {}, {}, {split: [] for split in SPLITS}
    for member in config["members"]:
        for split in SPLITS:
            member_names, member_labels, scores = member_scores(member, split, logger)
            if split not in names:
                names[split], labels[split] = member_names, member_labels
            elif member_names != names[split]:
                raise ValueError(f"{member['name']} scored a different {split} graph list")
            columns[split].append(_logit(scores))
        logger.info("ensemble: scored %s", member["name"])
    x = {split: np.stack(columns[split], axis=1) for split in SPLITS}
    y = {split: np.array([label != WHITE for label in labels[split]], dtype=int) for split in SPLITS}

    stacker = LogisticRegression(C=1.0, max_iter=1000)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    valid_cv = cross_val_predict(stacker, x["valid"], y["valid"], cv=folds, method="predict_proba")[:, 1]
    threshold = choose_threshold(y["valid"], valid_cv, criterion)["chosen"]["threshold"]
    review_recall = config.get("review_recall")
    review_threshold = None
    if review_recall is not None:
        review_threshold = min(threshold_for_recall(y["valid"], valid_cv, review_recall)["threshold"], threshold)
    stacker.fit(x["valid"], y["valid"])
    test_scores = stacker.predict_proba(x["test"])[:, 1]

    years = split_years(config, "test", names["test"], logger) if config.get("time_matched", True) else None
    members = {}
    for position, member in enumerate(config["members"]):
        valid_p = 1 / (1 + np.exp(-x["valid"][:, position]))
        test_p = 1 / (1 + np.exp(-x["test"][:, position]))
        member_threshold = choose_threshold(y["valid"], valid_p, criterion)["chosen"]["threshold"]
        members[member["name"]] = {"valid": summary(y["valid"], valid_p, member_threshold),
                                   "test": summary(y["test"], test_p, member_threshold, years)}
    mean_valid = x["valid"].mean(axis=1)
    mean_test = x["test"].mean(axis=1)
    mean_threshold = choose_threshold(y["valid"], mean_valid, criterion)["chosen"]["threshold"]

    report = family_report(labels["test"], test_scores, threshold, tuple(config.get("dominant_families", [])),
                           config.get("min_family_count", 10))
    result = {
        "version": config["version"], "criterion": criterion, "threshold": threshold,
        "members": members,
        "weights": dict(zip([m["name"] for m in config["members"]], stacker.coef_[0].round(4).tolist())),
        "mean_logit": {"valid": summary(y["valid"], mean_valid, mean_threshold),
                       "test": summary(y["test"], mean_test, mean_threshold, years)},
        "stacked": {"valid_cv": summary(y["valid"], valid_cv, threshold),
                    "test": summary(y["test"], test_scores, threshold, years)},
        "test_families": report,
        **({"review_band": {"recall_target": review_recall,
                            "valid_cv": review_band(labels["valid"], valid_cv, threshold, review_threshold),
                            "test": review_band(labels["test"], test_scores, threshold, review_threshold)}}
           if review_threshold is not None else {}),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(run_dir / "stacker.pkl", "wb") as handle:
        pickle.dump(stacker, handle)
    saved = {"names": np.array(names["test"]), "scores": test_scores}
    if review_threshold is not None:
        saved["tiers"] = tiers(test_scores, threshold, review_threshold)
    np.savez(run_dir / "scores_test.npz", **saved)
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    logger.info("Stacked ensemble test: ROC AUC %.4f, AP %.4f; threshold %.4f (%s): precision %.4f, recall %.4f\n%s",
                result["stacked"]["test"]["roc_auc"], result["stacked"]["test"]["average_precision"], threshold,
                criterion, result["stacked"]["test"]["at_threshold"]["precision"],
                result["stacked"]["test"]["at_threshold"]["recall"], format_report(report))
    if review_threshold is not None:
        band = result["review_band"]["test"]
        logger.info("Review band %.4f-%.4f (recall target %.2f on validation): test recall flag %.4f, flag+review "
                    "%.4f; review holds %d graphs (%d anomalies, %.1f%% of whites)", review_threshold, threshold,
                    review_recall, band["recall_flag"], band["recall_flag_or_review"],
                    band["tiers"]["review"]["graphs"], band["tiers"]["review"]["anomalies"],
                    100 * band["tiers"]["review"]["share_of_whites"])
    return result

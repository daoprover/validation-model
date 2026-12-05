"""Choose the anomaly decision threshold on the validation set.

The model is trained with a class-weighted loss, so its argmax decision
(anomaly when P(anomaly) > 0.5) leans towards flagging anomalies. A threshold
picked on the validation set trades a little recall for fewer false alarms.
The test set is never used to pick it.

Every tuning appends one line to ``threshold.jsonl`` next to the weights;
``testing.anomaly_threshold: "auto"`` uses the last line for those weights.
"""

import json
import os
import time

import numpy as np
from sklearn.metrics import precision_recall_curve

CRITERIA = ("f1", "f0.5")
_BETA = {"f1": 1.0, "f0.5": 0.5}


def threshold_log_path(model_path):
    return os.path.join(os.path.dirname(model_path) or ".", "threshold.jsonl")


def _rates(y_true, scores, threshold):
    predicted = scores >= threshold
    tp = int((predicted & (y_true == 1)).sum())
    fp = int((predicted & (y_true == 0)).sum())
    fn = int((~predicted & (y_true == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": float(threshold), "precision": precision, "recall": recall, "f1": f1,
            "true_positives": tp, "false_positives": fp, "false_negatives": fn}


def choose_threshold(y_true, scores, criterion="f1"):
    """Threshold on ``scores`` (P(anomaly)) that maximizes anomaly F1 (or F0.5) on ``y_true`` (1 = anomaly).

    F0.5 weighs precision twice as much as recall: fewer false alarms.

    Ties go to the highest threshold (fewest alarms). Returns the rates at the
    chosen threshold and at the argmax threshold 0.5 for comparison.
    """
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}")
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    if y_true.min() == y_true.max():
        raise ValueError("Threshold tuning needs both classes in the validation set")
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]
    beta2 = _BETA[criterion] ** 2
    score = np.where(precision + recall > 0,
                     (1 + beta2) * precision * recall / np.maximum(beta2 * precision + recall, 1e-12), 0.0)
    best = np.flatnonzero(score == score.max())[-1]
    return {"criterion": criterion, "chosen": _rates(y_true, scores, thresholds[best]),
            "argmax": _rates(y_true, scores, 0.5)}


def threshold_for_recall(y_true, scores, recall):
    """Highest threshold on ``scores`` whose anomaly recall on ``y_true`` is at least ``recall``.

    Used for the review band: graphs between this threshold and the decision
    threshold go to manual review instead of being flagged.
    """
    if not 0 < recall <= 1:
        raise ValueError("recall must be in (0, 1]")
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    if not y_true.any():
        raise ValueError("A recall target needs anomalies in the validation set")
    positives = np.sort(scores[y_true == 1])[::-1]
    return _rates(y_true, scores, positives[int(np.ceil(recall * len(positives))) - 1])


def tune_threshold(hyperparams, logger, criterion=None):
    """Score the validation set with ``testing.model_path``, choose a threshold and append it to the log."""
    from models.gnn.gat.test_gat import TestGAT

    directory = hyperparams.dataset.valid
    if not os.path.isdir(directory):
        raise ValueError(f"Threshold tuning needs the validation directory {directory}")
    criterion = criterion or getattr(hyperparams.testing, "threshold_criterion", "f1")
    tester = TestGAT(hyperparams, logger, directory=directory, check_leakage=False)
    labels, probs = tester.scores(tester.loader)
    anomaly_id = int(tester.label_encoder.transform(["anomaly"])[0])
    result = choose_threshold(labels == anomaly_id, probs[:, anomaly_id], criterion)
    record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "model_path": hyperparams.testing.model_path,
              "validation": directory, "graphs": int(len(labels)),
              "anomalies": int((labels == anomaly_id).sum()), **result}
    with open(threshold_log_path(hyperparams.testing.model_path), "a") as handle:
        handle.write(json.dumps(record) + "\n")
    for name in ("argmax", "chosen"):
        rates = result[name]
        logger.info("%s threshold %.4f: anomaly precision %.4f, recall %.4f, F1 %.4f (%s false alarms, %s missed)",
                    name, rates["threshold"], rates["precision"], rates["recall"], rates["f1"],
                    rates["false_positives"], rates["false_negatives"])
    return record


def resolve_threshold(value, model_path):
    """``testing.anomaly_threshold``: ``None`` (argmax), a number, or ``"auto"`` (last tuning of ``model_path``)."""
    if value is None or isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    if value != "auto":
        raise ValueError(f"anomaly_threshold must be null, a number or 'auto', not {value!r}")
    path = threshold_log_path(model_path)
    records = []
    if os.path.exists(path):
        with open(path) as handle:
            records = [json.loads(line) for line in handle if line.strip()]
    records = [r for r in records if os.path.normpath(r["model_path"]) == os.path.normpath(model_path)]
    if not records:
        raise ValueError(f"anomaly_threshold is 'auto' but {path} has no tuning for {model_path}; "
                         "run `python cli.py tune-threshold` first")
    return records[-1]["chosen"]["threshold"]

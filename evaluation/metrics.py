"""Per-graph evaluation metrics of rule 1.9 (paper run), on stored scores.

Every function takes 0/1 labels ``y`` (1 = anomaly), scores ``s`` (P(anomaly)) and,
where it matters, per-graph multiplicities ``w`` (bootstrap resampling is expressed
as integer weights: a graph drawn k times has weight k, which gives exactly the
metric of the resampled set). ``w=None`` means every graph once.

Definitions follow the existing code so that recomputed numbers equal the published
ones: AP and ROC AUC from scikit-learn; era-neutral weights as
``evaluation.time_match`` (whites reweighted to the anomalies' year-bin shares, bins
of ``time_match.YEAR_BINS`` over ``year_med``); per-family and macro family AP as
``evaluation.families.family_report``; review band as ``evaluation.ensemble``.
"""

import math
from collections import Counter

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from evaluation.families import WHITE, category_of, family_of
from evaluation.time_match import YEAR_BINS

# Rule 1.9 / C27: the coded false-alarm rates of Figure 7 (report/paper_notes_data.py:69).
FALSE_ALARM_RATES = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
RECALL_LEVELS = (0.3, 0.5, 0.7, 0.9)
BASE_RATES = (0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05)
FALSE_ALARM_BUDGET = 300
CALIBRATION_BINS = 10


def _w(w, n):
    return np.ones(n, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)


def ap(y, s, w=None):
    y = np.asarray(y)
    if w is not None:
        w = np.asarray(w, dtype=np.float64)
        keep = w > 0
        y, s, w = y[keep], np.asarray(s)[keep], w[keep]
    if y.size == 0 or y.min() == y.max():
        return math.nan
    return float(average_precision_score(y, s, sample_weight=w))


def roc_auc(y, s, w=None):
    y = np.asarray(y)
    if w is not None:
        w = np.asarray(w, dtype=np.float64)
        keep = w > 0
        y, s, w = y[keep], np.asarray(s)[keep], w[keep]
    if y.size == 0 or y.min() == y.max():
        return math.nan
    return float(roc_auc_score(y, s, sample_weight=w))


def era_bins(year_med):
    """Year bin of every graph exactly as ``time_match.matched_weights`` (NaN year -> bin -1)."""
    years = np.asarray(year_med, dtype=np.float64)
    return np.where(np.isnan(years), -1,
                    np.clip(np.digitize(np.nan_to_num(years), YEAR_BINS) - 1, 0, len(YEAR_BINS) - 2)).astype(int)


def era_weights(y, bins, w=None):
    """Era-neutral weights for the (multi)set given by multiplicities ``w``.

    Anomalies keep their multiplicity; whites in bin b get multiplicity ×
    (anomaly share of b) / (white share of b), shares counted with ``w``. With
    ``w=None`` this equals ``time_match.matched_weights`` (tested).
    """
    y = np.asarray(y).astype(int)
    bins = np.asarray(bins)
    w = _w(w, len(y))
    anomalies, whites = max(w[y == 1].sum(), 1e-300), max(w[y == 0].sum(), 1e-300)
    out = w.copy()
    for value in np.unique(bins):
        in_bin = bins == value
        anomaly_share = w[in_bin & (y == 1)].sum() / anomalies
        white_share = w[in_bin & (y == 0)].sum() / whites
        out[in_bin & (y == 0)] *= anomaly_share / white_share if white_share else 0.0
    return out


def era_neutral(y, s, bins, w=None):
    weights = era_weights(y, bins, w)
    return {"average_precision": ap(y, s, weights), "roc_auc": roc_auc(y, s, weights)}


def rates_at(y, s, threshold, w=None):
    """Precision, recall, false-alarm rate and counts at ``threshold`` (score >= threshold is flagged)."""
    y = np.asarray(y).astype(int)
    w = _w(w, len(y))
    flag = np.asarray(s) >= threshold
    tp, fp = float(w[flag & (y == 1)].sum()), float(w[flag & (y == 0)].sum())
    fn, tn = float(w[~flag & (y == 1)].sum()), float(w[~flag & (y == 0)].sum())
    return {"threshold": float(threshold), "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0, "false_alarm_rate": fp / (fp + tn) if fp + tn else 0.0,
            "flagged": tp + fp, "true_positives": tp, "false_positives": fp, "false_negatives": fn}


def recall_at_false_alarm_rates(y, s, rates=FALSE_ALARM_RATES):
    """Recall (TPR) at the highest threshold whose false-alarm rate is at most each rate (paper_notes_data.py)."""
    fpr, tpr, _ = roc_curve(y, s)
    return {str(rate): float(tpr[fpr <= rate].max()) for rate in rates}


def precision_at_recall(y, s, levels=RECALL_LEVELS):
    from sklearn.metrics import precision_recall_curve

    precision, recall, _ = precision_recall_curve(y, s)
    return {str(level): float(precision[recall >= level].max()) for level in levels}


def anomalies_at_false_alarms(y, s, budget=FALSE_ALARM_BUDGET):
    """Anomalies ranked above the (budget+1)-th white, i.e. found while raising at most ``budget`` false alarms.

    Graphs are taken in descending score order; ties are not split (a tie block
    is taken only if it keeps the false alarms within the budget).
    """
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    last = np.r_[ss[1:] != ss[:-1], True]  # end of each tie block
    false_alarms = np.cumsum(ys == 0)[last]
    found = np.cumsum(ys == 1)[last]
    ok = false_alarms <= budget
    return int(found[ok].max()) if ok.any() else 0


def recall_by_year(y, s, threshold, year_med):
    """Recall at ``threshold`` per calendar year ``floor(year_med)`` of the anomalies (paper ^x8 definition)."""
    y = np.asarray(y).astype(int)
    years = np.asarray(year_med, dtype=np.float64)
    flag = np.asarray(s) >= threshold
    out = {}
    for year in sorted({int(v) for v in np.floor(years[(y == 1) & ~np.isnan(years)])}):
        member = (y == 1) & (np.floor(years) == year)
        out[str(year)] = {"anomalies": int(member.sum()), "recall": float(flag[member].mean())}
    return out


def ap_by_year(y, s, year_med):
    """AP within each calendar year (anomalies and whites of that year only)."""
    years = np.floor(np.asarray(year_med, dtype=np.float64))
    y = np.asarray(y).astype(int)
    out = {}
    for year in sorted({int(v) for v in years[~np.isnan(years)]}):
        member = years == year
        out[str(year)] = {"graphs": int(member.sum()), "anomalies": int(y[member].sum()), "ap": ap(y[member], np.asarray(s)[member])}
    return out


def by_group(y, s, threshold, groups, min_count=1):
    """Per anomaly group (category, family …): count, recall at ``threshold`` and AP against all whites."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=np.float64)
    groups = np.asarray(groups, dtype=object)
    flag = s >= threshold
    white = y == 0
    out = {}
    for group, count in Counter(groups[y == 1]).most_common():
        if count < min_count:
            continue
        member = (groups == group) & (y == 1)
        subset = white | member
        out[str(group)] = {"n": int(count), "recall": float(flag[member].mean()),
                           "ap_vs_white": ap(member[subset].astype(int), s[subset])}
    return out


def categories(raw_labels):
    return np.array([WHITE if label == WHITE else category_of(label) for label in raw_labels], dtype=object)


def families(raw_labels):
    return np.array([family_of(label) for label in raw_labels], dtype=object)


def without_groups(y, s, groups, drop, w=None):
    """AP with the anomalies of the groups in ``drop`` removed (whites kept)."""
    keep = (np.asarray(y) == 0) | ~np.isin(np.asarray(groups, dtype=object), list(drop))
    return ap(np.asarray(y)[keep], np.asarray(s)[keep], None if w is None else np.asarray(w)[keep])


def large_families(y, fams, min_count=10):
    """Families with at least ``min_count`` anomalies (the macro set; 36 on the split_v4 test set)."""
    counts = Counter(np.asarray(fams, dtype=object)[np.asarray(y) == 1])
    return sorted(f for f, n in counts.items() if n >= min_count)


def macro_family_ap(y, s, fams, min_count=10, w=None, keep=None):
    """Mean family-vs-all-whites AP over the families in ``keep`` (default: ``large_families``).

    For bootstrap resamples pass ``keep`` fixed from the full set, so the family
    list does not change between draws; a family absent from a draw is skipped.
    """
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=np.float64)
    fams = np.asarray(fams, dtype=object)
    w = _w(w, len(y))
    white = y == 0
    values = []
    for family in (large_families(y, fams, min_count) if keep is None else keep):
        member = (fams == family) & (y == 1)
        if not w[member].any():
            continue
        subset = white | member
        values.append(ap(member[subset].astype(int), s[subset], w[subset]))
    values = [v for v in values if not math.isnan(v)]
    return float(np.mean(values)) if values else math.nan


def brier(y, s, w=None):
    y = np.asarray(y, dtype=np.float64)
    w = _w(w, len(y))
    return float(np.sum(w * (np.asarray(s, dtype=np.float64) - y) ** 2) / w.sum())


def calibration_table(y, s, bins=CALIBRATION_BINS):
    """Equal-width score bins: graphs, mean score, observed anomaly rate; plus the expected calibration error."""
    y = np.asarray(y, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(s, edges[1:-1]), 0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        member = index == b
        n = int(member.sum())
        row = {"lo": float(edges[b]), "hi": float(edges[b + 1]), "graphs": n,
               "mean_score": float(s[member].mean()) if n else math.nan,
               "anomaly_rate": float(y[member].mean()) if n else math.nan}
        if n:
            ece += n / len(y) * abs(row["mean_score"] - row["anomaly_rate"])
        rows.append(row)
    return {"bins": rows, "expected_calibration_error": float(ece)}


def precision_at_base_rate(recall, false_alarm_rate, base_rates=BASE_RATES):
    """pi R / (pi R + (1 - pi) FAR) for each assumed base rate pi (paper ^x6b)."""
    out = {}
    for pi in base_rates:
        denominator = pi * recall + (1 - pi) * false_alarm_rate
        out[str(pi)] = float(pi * recall / denominator) if denominator else math.nan
    return out


def white_kind_false_alarms(y, s, threshold, white_kind):
    """Table 16: per kind of white graph, graphs, false alarms at ``threshold`` and false-alarm rate."""
    y = np.asarray(y).astype(int)
    kinds = np.asarray(white_kind, dtype=object)
    flag = np.asarray(s) >= threshold
    out = {}
    for kind, count in Counter(kinds[y == 0]).most_common():
        member = (kinds == kind) & (y == 0)
        out[str(kind)] = {"graphs": int(count), "false_alarms": int(flag[member].sum()),
                          "false_alarm_rate": float(flag[member].mean())}
    return out


def review_band(raw_labels, s, threshold, review_threshold):
    from evaluation.ensemble import review_band as band

    out = band(list(raw_labels), s, threshold, review_threshold)
    return out

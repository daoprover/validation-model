"""Era-neutral (time-matched) metrics.

White and anomaly graphs come from different years (ransomware peaked in
2016-2017, white samples cover 2013-2024), so the calendar year alone separates
them (ROC AUC ~0.78 on split v3). Fees and amounts change with the era too, so
a model can score well partly by recognizing the era. Time-matched metrics
weight the white graphs so that their year distribution (median transaction
year, ``year_med`` of ``models/tabular/features.py``) equals the anomalies';
a model that only knows the era then scores ROC AUC 0.5.
"""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

YEAR_BINS = np.array([2009, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2027])


def matched_weights(y, years):
    """Per-graph weights: anomalies 1, whites reweighted to the anomalies' year-bin distribution.

    Whites in a bin without anomalies get weight 0; graphs without a known year
    form their own bin.
    """
    y = np.asarray(y).astype(int)
    years = np.asarray(years, dtype=np.float64)
    bins = np.where(np.isnan(years), -1, np.clip(np.digitize(np.nan_to_num(years), YEAR_BINS) - 1, 0,
                                                  len(YEAR_BINS) - 2))
    weights = np.ones(len(y), dtype=np.float64)
    anomalies, whites = max(1, (y == 1).sum()), max(1, (y == 0).sum())
    for value in np.unique(bins):
        in_bin = bins == value
        anomaly_share = (in_bin & (y == 1)).sum() / anomalies
        white_share = (in_bin & (y == 0)).sum() / whites
        weights[in_bin & (y == 0)] = anomaly_share / white_share if white_share else 0.0
    return weights


def time_matched_metrics(y, scores, years):
    weights = matched_weights(y, years)
    return {"roc_auc": float(roc_auc_score(y, scores, sample_weight=weights)),
            "average_precision": float(average_precision_score(y, scores, sample_weight=weights))}

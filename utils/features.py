"""Deterministic feature extraction shared by the graph datasets."""

import math

NODE_FEATURE_KEYS = (
    "total_sent",
    "total_received",
    "num_transactions",
    "total_fees",
    "avg_transaction_value",
)

EDGE_FEATURE_KEYS = ("amount", "fee", "size", "timestamp")


def _as_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _legacy_attvalues(attrs):
    """Read old hand-authored ``attvalues`` structures, if present."""
    values = attrs.get("attvalues")
    if isinstance(values, dict):
        return [_as_float(values[key]) for key in sorted(values)]
    if isinstance(values, (list, tuple)):
        parsed = []
        for value in values:
            if isinstance(value, dict):
                parsed.append(_as_float(value.get("value")))
            else:
                parsed.append(_as_float(value))
        return parsed
    return None


def feature_vector(attrs, keys):
    """Return a fixed-width numeric vector with stable, documented ordering."""
    if any(key in attrs for key in keys):
        return [_as_float(attrs.get(key)) for key in keys]

    legacy = _legacy_attvalues(attrs)
    if legacy is None:
        return [0.0] * len(keys)
    return (legacy + [0.0] * len(keys))[: len(keys)]


def node_feature_vector(attrs):
    return feature_vector(attrs, NODE_FEATURE_KEYS)


def edge_feature_vector(attrs):
    return feature_vector(attrs, EDGE_FEATURE_KEYS)


def _signed_log1p(value):
    return math.copysign(math.log1p(abs(value)), value)


def model_node_feature_vector(attrs):
    """Scale non-negative count/value features without fitting on test data."""
    return [_signed_log1p(value) for value in node_feature_vector(attrs)]


def graph_reference_time(edge_attrs):
    """Earliest known (positive) edge timestamp in a graph, or 0.0 if none."""
    timestamps = [edge_feature_vector(attrs)[3] for attrs in edge_attrs]
    known = [timestamp for timestamp in timestamps if timestamp > 0]
    return min(known) if known else 0.0


def model_edge_feature_vector(attrs, reference_time):
    """Scale amount/fee/size logarithmically; express time relative to the graph.

    The time feature is ``log1p(seconds since reference_time)``, where
    ``reference_time`` is the graph's first transaction. Absolute Unix time
    is deliberately not exposed: anomaly and white graphs were collected
    from different years, so an absolute timestamp lets the model separate
    the classes by era instead of by behavior. Missing timestamps map to 0.
    """
    amount, fee, size, timestamp = edge_feature_vector(attrs)
    elapsed = timestamp - reference_time if timestamp > 0 and reference_time > 0 else 0.0
    return [
        _signed_log1p(amount),
        _signed_log1p(fee),
        _signed_log1p(size),
        math.log1p(max(0.0, elapsed)),
    ]


EDGE_TIME_FEATURES = ("time_of_day", "relative", "both")


def edge_feature_dim(time_feature="relative"):
    """Width of the vectors ``model_edge_feature_vectors`` returns for ``time_feature``."""
    return {"time_of_day": 3 + 4, "relative": 4, "both": 4 + 4}[time_feature]


def time_of_day_one_hot(timestamp):
    """One-hot of the paper's UTC time-of-day label (morning, afternoon, evening, night).

    A missing or non-positive timestamp gives all zeros instead of "night".
    """
    one_hot = [0.0] * 4
    if _as_float(timestamp) > 0:
        one_hot[timestamp_bucket(timestamp)] = 1.0
    return one_hot


def model_edge_feature_vectors(graph, time_feature="relative"):
    """Model edge features for every edge of a networkx graph, in edge order.

    ``time_feature`` selects how the transaction time enters the model:

    - ``"time_of_day"``: log amount, fee, size + one-hot of the time-of-day
      label (6-hour UTC buckets, as in the paper);
    - ``"relative"``: log amount, fee, size + log seconds since the graph's
      first transaction;
    - ``"both"``: the relative vector followed by the time-of-day one-hot.
    """
    if time_feature not in EDGE_TIME_FEATURES:
        raise ValueError(f"time_feature must be one of {EDGE_TIME_FEATURES}, got {time_feature!r}")
    edge_attrs = [attrs for _, _, attrs in graph.edges(data=True)]
    reference_time = graph_reference_time(edge_attrs)
    vectors = []
    for attrs in edge_attrs:
        relative = model_edge_feature_vector(attrs, reference_time)
        if time_feature == "relative":
            vectors.append(relative)
            continue
        one_hot = time_of_day_one_hot(edge_feature_vector(attrs)[3])
        vectors.append(relative[:3] + one_hot if time_feature == "time_of_day" else relative + one_hot)
    return vectors


def timestamp_bucket(timestamp):
    """Map a Unix timestamp to a UTC six-hour bucket."""
    try:
        hour = (float(timestamp) % 86400) // 3600
    except (TypeError, ValueError):
        return 3
    if 6 <= hour < 12:
        return 0
    if 12 <= hour < 18:
        return 1
    if 18 <= hour < 24:
        return 2
    return 3

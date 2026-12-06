"""Paired and cluster bootstrap with draws shared across models (rule 1.10, C14).

A draw is stored as indices and applied as integer multiplicities (weights): a
graph drawn k times gets weight k, which gives exactly the metric of the resampled
set (AP and ROC AUC accept ``sample_weight``). Every model of one evaluation is
scored on the *same* draws, so differences between models are paired.

- ``iid``: graphs drawn with replacement, ``n`` per draw.
- ``cluster``: clusters (e.g. transaction-connected components) drawn with
  replacement, ``n_clusters`` per draw; every graph of a drawn cluster gets the
  cluster's multiplicity.

Draws are created once from a seed, saved (``save_draws``) and reloaded, so later
evaluations reuse identical resamples. Intervals condition on fitted stackers and
thresholds (training variance is covered by seeds).
"""

import hashlib
import json
from pathlib import Path

import numpy as np

N_BOOT = 1000
SEED = 20261205


def _index_dtype(n):
    return np.uint16 if n <= np.iinfo(np.uint16).max + 1 else np.uint32


class Draws:
    """Bootstrap draws over ``n`` graphs: ``kind`` iid or cluster, indices into graphs or clusters."""

    def __init__(self, kind, indices, n, cluster_of=None, seed=None, names_digest=None):
        if kind not in ("iid", "cluster"):
            raise ValueError("kind must be 'iid' or 'cluster'")
        self.kind, self.indices, self.n, self.seed = kind, np.asarray(indices), int(n), seed
        self.cluster_of = None if cluster_of is None else np.asarray(cluster_of, dtype=np.int64)
        self.names_digest = names_digest
        if kind == "cluster" and self.cluster_of is None:
            raise ValueError("cluster draws need cluster_of")

    def __len__(self):
        return len(self.indices)

    def weights(self, b):
        """Integer multiplicity of every graph in draw ``b``."""
        if self.kind == "iid":
            return np.bincount(self.indices[b].astype(np.int64), minlength=self.n).astype(np.float64)
        per_cluster = np.bincount(self.indices[b].astype(np.int64), minlength=int(self.cluster_of.max()) + 1)
        return per_cluster[self.cluster_of].astype(np.float64)


def dense_clusters(cluster_ids):
    """Map arbitrary cluster labels to 0..k-1 (graphs with a missing label become singleton clusters)."""
    labels = np.asarray(cluster_ids, dtype=object)
    missing = np.array([v is None or (isinstance(v, float) and np.isnan(v)) for v in labels])
    labels = labels.copy()
    labels[missing] = [f"__single_{i}" for i in np.flatnonzero(missing)]
    _, dense = np.unique(labels.astype(str), return_inverse=True)
    return dense.astype(np.int64)


def names_digest(names):
    return hashlib.sha256("\n".join(map(str, names)).encode()).hexdigest()


def make_draws(n, n_boot=N_BOOT, seed=SEED, cluster_ids=None, names=None):
    rng = np.random.default_rng(seed)
    digest = names_digest(names) if names is not None else None
    if cluster_ids is None:
        indices = rng.integers(0, n, size=(n_boot, n), dtype=np.int64).astype(_index_dtype(n))
        return Draws("iid", indices, n, seed=seed, names_digest=digest)
    cluster_of = dense_clusters(cluster_ids)
    if len(cluster_of) != n:
        raise ValueError("cluster_ids must have one entry per graph")
    k = int(cluster_of.max()) + 1
    indices = rng.integers(0, k, size=(n_boot, k), dtype=np.int64).astype(_index_dtype(k))
    return Draws("cluster", indices, n, cluster_of=cluster_of, seed=seed, names_digest=digest)


def save_draws(draws, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {} if draws.cluster_of is None else {"cluster_of": draws.cluster_of}
    np.savez(path, kind=draws.kind, indices=draws.indices, n=draws.n, seed=-1 if draws.seed is None else draws.seed,
             names_digest=draws.names_digest or "", **extra)
    return path


def load_draws(path, names=None):
    z = np.load(path, allow_pickle=False)
    digest = str(z["names_digest"]) or None
    if names is not None and digest is not None and digest != names_digest(names):
        raise ValueError(f"{path}: draws were made for a different graph list")
    seed = int(z["seed"])
    return Draws(str(z["kind"]), z["indices"], int(z["n"]), z["cluster_of"] if "cluster_of" in z.files else None,
                 None if seed < 0 else seed, digest)


def draws_for(n, kind, path=None, n_boot=N_BOOT, seed=SEED, cluster_ids=None, names=None):
    """Load saved draws from ``path`` if present (checking the graph list), else make and save them."""
    if path is not None and Path(path).exists():
        draws = load_draws(path, names)
        if draws.n != n or draws.kind != kind or len(draws) != n_boot:
            raise ValueError(f"{path}: saved draws do not match (n {draws.n}, kind {draws.kind}, {len(draws)} draws)")
        return draws
    draws = make_draws(n, n_boot, seed, cluster_ids if kind == "cluster" else None, names)
    if path is not None:
        save_draws(draws, path)
    return draws


def cluster_summary(cluster_ids):
    """Cluster count, size distribution and Kish effective number of clusters (sum n)^2 / sum n^2."""
    sizes = np.bincount(dense_clusters(cluster_ids)).astype(np.float64)
    quantiles = {f"p{q}": float(np.percentile(sizes, q)) for q in (50, 90, 99)}
    return {"clusters": int(len(sizes)), "graphs": int(sizes.sum()), "largest": int(sizes.max()),
            "largest_share": float(sizes.max() / sizes.sum()), "singletons": int((sizes == 1).sum()),
            "size_quantiles": quantiles, "effective_clusters": float(sizes.sum() ** 2 / np.sum(sizes ** 2))}


def run(models, metrics, draws):
    """``{model: {metric: array[n_boot]}}`` for ``metrics`` = {name: f(scores, weights) -> float}."""
    out = {model: {name: np.empty(len(draws)) for name in metrics} for model in models}
    for b in range(len(draws)):
        w = draws.weights(b)
        for model, scores in models.items():
            for name, function in metrics.items():
                out[model][name][b] = function(scores, w)
    return out


def interval(values, level=0.95):
    values = np.asarray(values, dtype=np.float64)
    values = values[~np.isnan(values)]
    if not len(values):
        return {"mean": None, "lo": None, "hi": None, "draws": 0}
    tail = (1 - level) / 2 * 100
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "lo": float(np.percentile(values, tail)), "hi": float(np.percentile(values, 100 - tail)),
            "draws": int(len(values))}


def summarize(distributions, point, pairs=(), level=0.95):
    """Intervals per model and metric, and paired differences ``a - b`` for each pair (a, b)."""
    out = {"models": {}, "differences": {}}
    for model, by_metric in distributions.items():
        out["models"][model] = {name: {"point": point.get(model, {}).get(name), **interval(values, level)}
                                for name, values in by_metric.items()}
    for a, b in pairs:
        key = f"{a} - {b}"
        out["differences"][key] = {}
        for name in distributions[a]:
            diff = distributions[a][name] - distributions[b][name]
            p_a, p_b = point.get(a, {}).get(name), point.get(b, {}).get(name)
            summary = interval(diff, level)
            summary["point"] = None if p_a is None or p_b is None else float(p_a - p_b)
            summary["share_above_zero"] = float(np.mean(diff[~np.isnan(diff)] > 0)) if np.any(~np.isnan(diff)) else None
            out["differences"][key][name] = summary
    return out


def to_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=float))

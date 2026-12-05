"""Ransomware families of the anomaly labels, family-balanced weights and per-family metrics.

Raw labels carry the label source as a prefix (``princetonCerber``,
``montrealCryptoLocker``, ``paduaCryptoWall``, ``ransomwhereConti``). The
family drops the prefix, so the same family from two sources is one family
(``princetonLocky`` and ``ransomwhereLocky`` are both ``Locky``).
``ransomwhereUnlabeled`` stays its own group: its family is unknown.
"""

import math
import re
from collections import Counter

import numpy as np
from sklearn.metrics import average_precision_score

WHITE = "white"
SOURCES = ("princeton", "montreal", "padua", "ransomwhere", "conti", "ofac", "sanction", "realcats", "graphsense", "wyb")
# Category of a label by its source; Real-CATS and GraphSense labels carry it in the label table.
SOURCE_CATEGORIES = {"princeton": "ransomware", "montreal": "ransomware", "padua": "ransomware",
                     "ransomwhere": "ransomware", "conti": "ransomware", "ofac": "ransomware", "sanction": "sanctions"}
_PREFIX = re.compile(r"^(%s)(.+)$" % "|".join(SOURCES))


def source_of(label):
    """``"princetonCerber"`` -> ``"princeton"``; ``"white"`` -> ``"white"``; unknown -> ``""``."""
    if label == WHITE:
        return WHITE
    match = _PREFIX.match(label or "")
    return match.group(1) if match else ""


def family_of(label):
    """``"princetonCerber"`` -> ``"Cerber"``; ``"white"`` -> ``"white"``."""
    if label == WHITE:
        return WHITE
    match = _PREFIX.match(label or "")
    if not match:
        return label or "unknown"
    family = match.group(2)
    return "ransomwhereUnlabeled" if family == "Unlabeled" else family


def category_of(label):
    """``"princetonCerber"`` -> ``"ransomware"``; ``"realcatsSextortionScam"`` -> ``"extortion"``; white -> white."""
    if label == WHITE:
        return WHITE
    source = source_of(label)
    if source in SOURCE_CATEGORIES:
        return SOURCE_CATEGORIES[source]
    family = family_of(label)
    if source in ("realcats", "wyb", "graphsense"):
        from index.external_labels import (GRAPHSENSE_PACKS, GRAPHSENSE_V3_FAMILIES, REALCATS_CATEGORIES,
                                           realcats_category)

        if source == "graphsense":
            for name, category in GRAPHSENSE_PACKS.values():
                if name == family:
                    return category
            if family in GRAPHSENSE_V3_FAMILIES:
                return GRAPHSENSE_V3_FAMILIES[family]
        for category, tags in REALCATS_CATEGORIES.items():
            if any(re.sub(r"[^0-9A-Za-z]+", "", tag) == family for tag in tags):
                return category
        # Real-CATS: scam-like tags; WatchYourBack and GraphSense: the rest are named ransomware families.
        return realcats_category(family) or ("other" if source == "realcats" else "ransomware")
    return "ransomware" if source else "other"


def matches(label, spec):
    """Does a raw label belong to a group ``spec``?

    A spec is a family name (``"Cerber"``), a raw label (``"princetonCerber"``),
    ``"source:<prefix>"`` (``"source:ransomwhere"``) or ``"category:<name>"``
    (``"category:scam"``). White never matches.
    """
    if label == WHITE:
        return False
    if spec.startswith("category:"):
        return category_of(label) == spec[len("category:"):]
    if spec.startswith("source:"):
        return source_of(label) == spec[len("source:"):]
    return family_of(label) == spec or label == spec


def in_group(label, group):
    """In ``group`` (a list of specs): matches a spec and no ``"-"``-prefixed exception.

    ``["source:ransomwhere", "-Locky"]`` is every Ransomwhere family except Locky.
    """
    positive = [spec for spec in group if not spec.startswith("-")]
    negative = [spec[1:] for spec in group if spec.startswith("-")]
    return any(matches(label, spec) for spec in positive) and not any(matches(label, spec) for spec in negative)


def family_weights(raw_labels, power=0.0, cap=None):
    """Per-graph training weights that limit the influence of large anomaly families.

    An anomaly of family ``f`` with ``n_f`` training graphs gets ``n_f ** -power``
    (``power=1``: every family counts equally; ``0.5``: square-root damping), and with
    ``cap`` additionally ``min(1, cap / n_f)`` (the expected effect of sampling at most
    ``cap`` graphs of a family per epoch). Anomaly weights are rescaled to average 1,
    so the total anomaly weight, and with it the class balance, is unchanged.
    White graphs keep weight 1.
    """
    families = [family_of(label) for label in raw_labels]
    counts = Counter(family for family in families if family != WHITE)
    raw = {}
    for family, count in counts.items():
        weight = count ** -power if power else 1.0
        if cap:
            weight *= min(1.0, cap / count)
        raw[family] = weight
    anomalies = sum(counts.values())
    scale = anomalies / sum(raw[f] * n for f, n in counts.items()) if anomalies else 1.0
    return [1.0 if family == WHITE else raw[family] * scale for family in families]


def _ap(y, scores):
    return float(average_precision_score(y, scores)) if 0 < y.sum() < len(y) else math.nan


def family_report(raw_labels, scores, threshold=0.5, dominant=("Cerber", "Locky"), min_count=10):
    """Per-family test metrics; ``scores`` are P(anomaly), in the order of ``raw_labels``.

    - ``per_family[f]``: count, recall at ``threshold`` and AP of family ``f`` against
      all white graphs (each family scored as if it were the only anomaly class).
    - ``ap_without_dominant``: AP with the ``dominant`` families removed.
    - ``macro_ap`` / ``macro_recall``: unweighted means over families with at least
      ``min_count`` graphs, so every family counts the same.
    - ``false_alarm_rate``: share of white graphs flagged at ``threshold``.
    """
    families = np.array([family_of(label) for label in raw_labels], dtype=object)
    scores = np.asarray(scores, dtype=float)
    white = families == WHITE
    flagged = scores >= threshold
    per_family = {}
    for family, count in Counter(families[~white]).most_common():
        member = families == family
        subset = white | member
        per_family[family] = {
            "n": int(count),
            "recall": float(flagged[member].mean()),
            "ap_vs_white": _ap(member[subset].astype(int), scores[subset]),
        }
    large = [f for f, row in per_family.items() if row["n"] >= min_count]
    keep = white | ~np.isin(families, list(dominant))
    anomaly = (~white).astype(int)
    return {
        "threshold": float(threshold),
        "anomalies": int((~white).sum()),
        "whites": int(white.sum()),
        "ap": _ap(anomaly, scores),
        "ap_without_dominant": _ap(anomaly[keep], scores[keep]),
        "dominant": list(dominant),
        "macro_ap": float(np.nanmean([per_family[f]["ap_vs_white"] for f in large])) if large else math.nan,
        "macro_recall": float(np.mean([per_family[f]["recall"] for f in large])) if large else math.nan,
        "macro_families": large,
        "false_alarm_rate": float(flagged[white].mean()) if white.any() else math.nan,
        "per_family": per_family,
    }


def format_report(report, limit=25):
    """Readable table of ``family_report`` output for logs."""
    lines = [
        f"AP {report['ap']:.4f} | without {'+'.join(report['dominant'])} {report['ap_without_dominant']:.4f} | "
        f"macro AP {report['macro_ap']:.4f} | macro recall {report['macro_recall']:.4f} "
        f"(families with >= the minimum count: {len(report['macro_families'])}) | "
        f"false alarms {report['false_alarm_rate']:.4f} at threshold {report['threshold']:.4f}",
        f"{'family':28s} {'n':>6s} {'recall':>7s} {'AP vs white':>11s}",
    ]
    for family, row in list(report["per_family"].items())[:limit]:
        lines.append(f"{family:28s} {row['n']:6d} {row['recall']:7.3f} {row['ap_vs_white']:11.4f}")
    return "\n".join(lines)

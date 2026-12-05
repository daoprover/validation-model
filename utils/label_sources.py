"""Readers for additional labeled-address sources (beyond BitcoinHeist)."""

import json
import re


def _family_tag(family):
    """``"REvil / Sodinokibi"`` -> ``"REvilSodinokibi"`` (a label without spaces or punctuation)."""
    tag = re.sub(r"[^0-9A-Za-z]+", "", family or "")
    return tag or "Unlabeled"


def read_ransomwhere(path, prefix="ransomwhere"):
    """``{address: label}`` from a Ransomwhere export (Cable, 2024; CC BY 4.0).

    Labels are ``<prefix><Family>``, e.g. ``ransomwhereConti``; addresses
    without a family become ``<prefix>Unlabeled``. Only Bitcoin addresses
    are returned. Every label is an anomaly label (never ``white``).
    """
    with open(path, encoding="utf-8") as handle:
        rows = json.load(handle)
    labels = {}
    for row in rows:
        if row.get("blockchain", "bitcoin") != "bitcoin":
            continue
        address = (row.get("address") or "").strip()
        if address:
            labels.setdefault(address, f"{prefix}{_family_tag(row.get('family'))}")
    return labels


def read_labels_json(path, categories=None):
    """``{address: label}`` from a label table made by ``index/external_labels.py`` ``build_label_table``.

    ``categories`` limits it to those categories (e.g. ``["ransomware", "scam"]``); default all.
    """
    with open(path, encoding="utf-8") as handle:
        rows = json.load(handle)["labels"]
    return {row["address"]: row["label"] for row in rows if not categories or row["category"] in categories}


READERS = {"ransomwhere": read_ransomwhere, "labels_json": read_labels_json}


def read_extra_labels(specs, logger=None):
    """Merge ``[{"path", "format", "prefix"?}, ...]``; the first source to name an address wins."""
    merged = {}
    for spec in specs:
        reader = READERS.get(spec.get("format"))
        if reader is None:
            raise ValueError(f"Unknown label source format {spec.get('format')!r}; known: {sorted(READERS)}")
        kwargs = {"prefix": spec["prefix"]} if spec.get("prefix") else {}
        if spec.get("categories"):
            kwargs["categories"] = spec["categories"]
        labels = reader(spec["path"], **kwargs)
        added = 0
        for address, label in labels.items():
            if address not in merged:
                merged[address] = label
                added += 1
        if logger:
            logger.info("Label source %s: %s addresses (%s new)", spec["path"], len(labels), added)
    return merged

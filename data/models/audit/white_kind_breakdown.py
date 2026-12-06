"""Table 16 and the review-band category table for any stored ensemble (plan v1.1 C10, W4.4).

Parameterised successor of ``hard_white_breakdown.py`` / ``origin_breakdown.py`` (which hard-code e_4_0 and
list split folders on the HDD). Read-only; reads only small files:

    <ensemble dir>/scores_test.npz   names, scores (and tiers); labels come from --labels-from or graph_meta
    <ensemble dir>/result.json       threshold, review_band (test tiers and recall by category)
    graph_meta (--graph-meta)        raw_label, white_kind, white_batch, year   (W1, evaluation/graph_meta.py)
    fallback without graph_meta      data/external/hard_whites_v3.json -> white_kind (white batches and years need graph_meta)

False alarms by white kind (Table 16), block-sampled whites by year and by sampling batch (graph_meta only),
and the review band (flag / review / clear tiers; flag and flag + review recall by category) of the test split.

usage (from the main repository, dev worktree first on sys.path):
  python data/models/audit/white_kind_breakdown.py --ensemble data/models/v8/ensemble/e_8_1 \
      --labels-from data/models/v8/gine/v_12_0/scores_test.npz [--graph-meta runs/graph_meta.npz] \
      --out reports/w4/table16_e_8_1.json
"""
import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

WHITE = "white"
BLOCK_SAMPLED = "block_sampled"
# Paper Table 16 rows: kind -> row label (kinds not listed are reported under their own name).
TABLE16_ROWS = (
    ("Random sample from the chain", (BLOCK_SAMPLED,)),
    ("Exchange customers", ("exchange_customer",)),
    ("Exchanges", ("exchange",)),
    ("Lightning nodes", ("lightning",)),
    ("Miners", ("miner",)),
    ("Gambling, services, donations", ("gambling", "service", "donation")),
)


def read_meta(path):
    """``{column: list}`` of graph_meta: .npz (one array per column, W1 meta pass), .parquet, .csv / .csv.gz."""
    path = Path(path)
    if path.suffix == ".npz":
        table = np.load(path, allow_pickle=False)
        return {k: table[k].tolist() for k in table.files}
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pydict()
    opener = gzip.open if path.suffix == ".gz" else open
    columns = defaultdict(list)
    with opener(path, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            for key, value in row.items():
                columns[key].append(value)
    return dict(columns)


def _year(value):
    try:
        year = int(float(value))
    except (TypeError, ValueError):
        return -1
    return year if year > 0 else -1


def white_breakdown(labels, scores, threshold, white_kind, group_name="white_kind"):
    """``{kind: {...}}`` for the white graphs, grouped by ``white_kind`` (array aligned with ``labels``)."""
    labels, scores, kind = np.asarray(labels), np.asarray(scores, dtype=np.float64), np.asarray(white_kind)
    whites = labels == WHITE
    out = {}
    for value in sorted(set(kind[whites].tolist()), key=str):
        mask = whites & (kind == value)
        flagged = scores[mask] >= threshold
        out[str(value)] = {"graphs": int(mask.sum()), "false_alarms": int(flagged.sum()),
                           "false_alarm_rate": float(flagged.mean()) if mask.any() else math.nan,
                           "median_score": float(np.median(scores[mask])),
                           "score_p99": float(np.quantile(scores[mask], 0.99))}
    return out


def table16(by_kind):
    rows, seen = [], set()
    for label, kinds in TABLE16_ROWS:
        graphs = sum(by_kind.get(k, {}).get("graphs", 0) for k in kinds)
        alarms = sum(by_kind.get(k, {}).get("false_alarms", 0) for k in kinds)
        seen.update(kinds)
        rows.append({"row": label, "kinds": list(kinds), "graphs": graphs, "false_alarms": alarms,
                     "false_alarm_rate": alarms / graphs if graphs else math.nan})
    for kind, values in by_kind.items():
        if kind not in seen:
            rows.append({"row": kind, "kinds": [kind], "graphs": values["graphs"],
                         "false_alarms": values["false_alarms"], "false_alarm_rate": values["false_alarm_rate"]})
    return rows


def markdown(rows):
    lines = ["| White addresses | Graphs | False alarms | False-alarm rate |", "| --- | --- | --- | --- |"]
    for row in rows:
        rate = "–" if not row["graphs"] else f"{100 * row['false_alarm_rate']:.2f}%"
        lines.append(f"| {row['row']} | {row['graphs']:,} | {row['false_alarms']:,} | {rate} |")
    return "\n".join(lines)


def run(ensemble, labels_from=None, graph_meta=None, hard_whites="./data/external/hard_whites_v3.json"):
    ensemble = Path(ensemble)
    stored = np.load(ensemble / "scores_test.npz", allow_pickle=False)
    names, scores = stored["names"].tolist(), stored["scores"].astype(np.float64)
    result = json.loads((ensemble / "result.json").read_text())
    threshold = float(result["threshold"])
    meta = read_meta(graph_meta) if graph_meta else None
    by_name = {}
    if meta:
        position = {g: i for i, g in enumerate(meta["graph_id"])}
        missing = [n for n in names if n not in position]
        if missing:
            raise KeyError(f"{len(missing)} test graphs not in graph_meta (e.g. {missing[0]})")
        by_name = {c: [meta[c][position[n]] for n in names] for c in meta if c in
                   ("raw_label", "white_kind", "white_batch", "year")}
    if "labels" in stored.files:
        labels = stored["labels"].tolist()
    elif labels_from:
        other = np.load(labels_from, allow_pickle=False)
        if other["names"].tolist() != names:
            raise ValueError(f"{labels_from} lists other graphs (or another order) than {ensemble}/scores_test.npz")
        labels = other["labels"].tolist()
    elif meta:
        labels = by_name["raw_label"]
    else:
        raise ValueError("labels needed: --labels-from <member scores_test.npz> or --graph-meta")
    if meta and "raw_label" in by_name:
        bad = sum((a == WHITE) != (b == WHITE) for a, b in zip(labels, by_name["raw_label"]))
        if bad:
            raise ValueError(f"graph_meta raw_label disagrees with the stored labels for {bad} graphs")
    if meta and "white_kind" in by_name:
        kinds = [k if k else BLOCK_SAMPLED for k in by_name["white_kind"]]
        kind_source = "graph_meta"
    else:
        hard = {r["address"]: r["white_category"] for r in json.load(open(hard_whites))["labels"]}
        kinds = [hard.get(n, BLOCK_SAMPLED) for n in names]
        kind_source = str(hard_whites)
    labels_arr = np.array(labels)
    by_kind = white_breakdown(labels_arr, scores, threshold, np.array(kinds))
    out = {"ensemble": str(ensemble), "threshold": threshold, "white_kind_source": kind_source,
           "test_graphs": len(names), "whites": int((labels_arr == WHITE).sum()),
           "false_alarms": int(((labels_arr == WHITE) & (scores >= threshold)).sum()),
           "flagged_anomalies": int(((labels_arr != WHITE) & (scores >= threshold)).sum()),
           "by_white_kind": by_kind, "table16": table16(by_kind)}
    block = np.array(kinds) == BLOCK_SAMPLED
    if meta and "year" in by_name:
        years = np.array([_year(y) if b else -1 for y, b in zip(by_name["year"], block)])
        out["block_sampled_by_year"] = white_breakdown(labels_arr, scores, threshold,
                                                       np.where(block, years, -2))
        out["block_sampled_by_year"].pop("-2", None)
    if meta and "white_batch" in by_name:
        batches = np.array([b if b else "unknown" for b in by_name["white_batch"]])
        out["block_sampled_by_batch"] = white_breakdown(labels_arr, scores, threshold,
                                                        np.where(block, batches, "_not_block_sampled"))
        out["block_sampled_by_batch"].pop("_not_block_sampled", None)
    band = result.get("review_band", {}).get("test")
    if band:
        out["review_band"] = {"threshold": band["threshold"], "review_threshold": band["review_threshold"],
                              "tiers": band["tiers"], "recall_flag": band["recall_flag"],
                              "recall_flag_or_review": band["recall_flag_or_review"],
                              "by_category": band["by_category"]}
        if "tiers" in stored.files:  # cross-check the stored tiers against the stored scores
            tiers = Counter(stored["tiers"].tolist())
            out["review_band"]["stored_tier_counts"] = dict(tiers)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ensemble", required=True, help="directory with scores_test.npz and result.json")
    parser.add_argument("--labels-from", help="a member's scores_test.npz (same names, with labels)")
    parser.add_argument("--graph-meta", help="runs/graph_meta.npz (also .parquet / .csv.gz); enables years and batches")
    parser.add_argument("--hard-whites", default="./data/external/hard_whites_v3.json")
    parser.add_argument("--out", help="JSON output (default: print only)")
    args = parser.parse_args(argv)
    out = run(args.ensemble, args.labels_from, args.graph_meta, args.hard_whites)
    print(markdown(out["table16"]))
    print(f"total false alarms {out['false_alarms']}, flagged anomalies {out['flagged_anomalies']}, "
          f"threshold {out['threshold']:.4f}, white kinds from {out['white_kind_source']}")
    if "review_band" in out:
        band = out["review_band"]
        print("review band: " + ", ".join(f"{t} {v['graphs']} ({v['anomalies']} anomalies)"
                                          for t, v in band["tiers"].items()))
        for category, values in band["by_category"].items():
            print(f"  {category:20s} n={values['n']:5d} flag {values['recall_flag']:.3f} "
                  f"flag+review {values['recall_flag_or_review']:.3f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    main()

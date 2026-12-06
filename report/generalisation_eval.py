"""Evaluate plan §8.4 runs (forward-in-time arms A/B/C, rolling origin, leave-one-source-out) and the
exclusion-only rows, from stored scores. Runs are listed in data/models/paper/generalisation/manifest.json
(report/generalisation_jobs.py); trained models write scores_{valid,test}.npz next to model.pkl.

usage (working directory = main repository):
    python /home/sempai/Projects/vm-dev/report/generalisation_eval.py reports/generalisation.json reports/loso.json
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from evaluation import metrics as M
from evaluation import revalidate as R
from evaluation.families import WHITE, family_report

MANIFEST = Path("data/models/paper/generalisation/manifest.json")
FULL = {"v1": "data/models/v4/tabular/v_7_0", "v2": "data/models/v4/tabular/v_7_1", "v3": "data/models/v5/tabular/v_8_0",
        "v4a_exact": "data/models/paper/tabular/v_17_0", "v4": "data/models/v7/tabular/v_10_0", "v5": "data/models/v7/tabular/v_11_0"}
REFERENCE = [{"id": "e_8_1", "kind": "ensemble", "config": "models/ensemble/ensemble_v8_nc_replace.json"},
             {"id": "e_6_1", "kind": "ensemble", "config": "models/ensemble/ensemble_v7_f4a.json"},
             {"id": "gine_v_12_0", "kind": "single", "hyperparams": "models/gnn/gine/hyperparams_v8_nc.json", "member_kind": "gnn"},
             {"id": "sage_ae_v_12_0", "kind": "single", "hyperparams": "models/gnn/encoder/hyperparams_v8_nc.json",
              "member_kind": "gnn"}]


class Meta:
    def __init__(self):
        m = np.load("runs/graph_meta.npz", allow_pickle=False)
        self.m = m
        self.index = {g: i for i, g in enumerate(m["graph_id"].tolist())}

    def col(self, name, names):
        return self.m[name][[self.index[n] for n in names]]


def scores_of(run, names):
    z = np.load(f"{run}/scores_test.npz", allow_pickle=False)
    order = {n: i for i, n in enumerate(z["names"].tolist())}
    return z["scores"][[order[n] for n in names]]


def threshold_of(run):
    return json.loads(Path(f"{run}/result.json").read_text())["threshold"]


def subset_metrics(y, s, threshold, era_bins, fams, seen=None, min_family=10):
    out = {"graphs": int(len(y)), "anomalies": int(y.sum()), "ap": M.ap(y, s), "roc_auc": M.roc_auc(y, s),
           "era_neutral_ap": M.era_neutral(y, s, era_bins)["average_precision"],
           "recall_at_threshold": float((s[y == 1] >= threshold).mean()) if y.any() else None,
           "false_alarm_rate": float((s[y == 0] >= threshold).mean())}
    if seen is not None:
        white = y == 0
        for name, mask in (("seen_families", seen), ("unseen_families", ~seen)):
            member = (y == 1) & mask
            keep = white | member
            out[name] = {"anomalies": int(member.sum()), "ap_vs_whites": M.ap(member[keep].astype(int), s[keep]) if member.any() else None,
                         "recall_at_threshold": float((s[member] >= threshold).mean()) if member.any() else None}
        families = {}
        for f, n in Counter(fams[y == 1]).most_common():
            if n < min_family:
                continue
            member = (y == 1) & (fams == f)
            keep = white | member
            families[str(f)] = {"n": int(n), "seen": bool(seen[member][0]), "ap_vs_whites": M.ap(member[keep].astype(int), s[keep]),
                                "recall": float((s[member] >= threshold).mean())}
        out["families"] = families
        for kind in ("seen", "unseen"):
            values = [v["ap_vs_whites"] for v in families.values() if v["seen"] == (kind == "seen")]
            out[f"macro_ap_{kind}"] = float(np.mean(values)) if values else None
    return out


def forward(meta, manifest, test_names, test_raw):
    y_all = np.array([r != WHITE for r in test_raw], dtype=int)
    year_first, year_last = meta.col("year_first", test_names), meta.col("year_last", test_names)
    year_med = meta.col("year_med", test_names)
    fams = np.array(M.families(test_raw), dtype=object)
    m = meta.m
    out = {"definitions": manifest["definitions"], "cuts": {}}
    ref = {spec["id"]: (R.ensemble_model(spec, "legacy") if spec["kind"] == "ensemble" else R.single_model(spec)) for spec in REFERENCE}
    for spec_id, model in ref.items():
        assert model.names["test"] == test_names
    cuts = sorted({r["cut"] for r in manifest["runs"].values() if r["kind"] == "forward"})
    for cut in cuts:
        pre_train = (m["split"] == "train") & (m["year_last"] < cut + 1) & (m["label"] == 1)
        seen_families = set(M.families(m["raw_label"][pre_train].tolist()))
        seen = np.array([f in seen_families for f in fams])
        entry = {"seen_families_before_cut": len(seen_families), "subsets": {}}
        for subset, mask in (("late", year_last >= cut + 1), ("late_strict", year_first >= cut + 1)):
            y, f = y_all[mask], fams[mask]
            bins = M.era_bins(year_med[mask])
            rows = {}
            for fs, run in FULL.items():
                rows[f"A_{fs}"] = {"arm": "A", "set": fs, "run": run, "leaky_reference": fs in ("v4", "v5"),
                                   **subset_metrics(y, scores_of(run, test_names)[mask], threshold_of(run), bins, f, seen[mask])}
            for spec_id, model in ref.items():
                rows[f"A_{spec_id}"] = {"arm": "A", "set": spec_id, "run": model.info.get("dir", model.info.get("config")),
                                        "leaky_reference": spec_id in ("e_8_1", "gine_v_12_0", "sage_ae_v_12_0"),
                                        **subset_metrics(y, model.scores["test"][mask], model.threshold, bins, f, seen[mask])}
            for run_id, r in manifest["runs"].items():
                if r["kind"] != "forward" or r["cut"] != cut:
                    continue
                run = r["checkpoint"]
                if not Path(f"{run}/scores_test.npz").exists():
                    rows[f"{r['arm']}_{r['feature_set']}"] = {"arm": r["arm"], "set": r["feature_set"], "run": run, "status": "missing"}
                    continue
                rows[f"{r['arm']}_{r['feature_set']}"] = {
                    "arm": r["arm"], "set": r["feature_set"], "run": run, "leaky_reference": r.get("leaky_reference", False),
                    "rolling_origin": r.get("rolling_origin", False), "train_graphs": r["train_graphs"], "valid_graphs": r["valid_graphs"],
                    **subset_metrics(y, scores_of(run, test_names)[mask], threshold_of(run), bins, f, seen[mask])}
            entry["subsets"][subset] = rows
        out["cuts"][str(cut)] = entry
        late = entry["subsets"]["late"]
        print(f"cut {cut} (late test {late['A_v3']['graphs']} graphs, {late['A_v3']['anomalies']} anomalies; "
              f"seen families {len(seen_families)})")
        for key in sorted(late):
            v = late[key]
            if "ap" in v:
                print(f"   {key:22s} AP {v['ap']:.3f}  era-neutral {v['era_neutral_ap']:.3f}  recall {v['recall_at_threshold']:.3f}  "
                      f"seen {v['seen_families']['ap_vs_whites'] or float('nan'):.3f}  unseen {v['unseen_families']['ap_vs_whites'] or float('nan'):.3f}")
    return out


def loso(meta, manifest, test_names, test_raw):
    y = np.array([r != WHITE for r in test_raw], dtype=int)
    source, sources = meta.col("source", test_names), meta.col("source_set", test_names)
    out = {"definitions": {k: v for k, v in manifest["definitions"].items() if k.startswith("loso")}, "runs": {}}
    masks = {"ransomwhere_excl": {"prec": source == "ransomwhere"},
             "wyb": {"prec": source == "wyb", "member": np.array(["a:wyb" in s for s in sources])},
             "realcats": {"prec": source == "realcats", "member": np.array(["a:realcats" in s for s in sources])}}
    labels = {"wyb": "source + family shift (WatchYourBack: sextortion, clipper, Deadbolt, mixers, markets)"}
    for run_id, r in manifest["runs"].items():
        if r["kind"] != "loso":
            continue
        run = r["checkpoint"]
        if not Path(f"{run}/scores_test.npz").exists():
            out["runs"][run_id] = {"status": "missing"}
            continue
        held = masks[r["source"]][r["variant"]] & (y == 1)
        keep = (y == 0) | held
        rest = ~held
        full = FULL[r["feature_set"]]
        row = {"source": r["source"], "variant": r["variant"], "set": r["feature_set"], "label": labels.get(r["source"], ""),
               "removed_train_anomalies": r["removed_train_anomalies"], "held_out_test_anomalies": int(held.sum())}
        for name, path in (("held_out_model", run), ("full_model", full)):
            s, t = scores_of(path, test_names), threshold_of(path)
            row[name] = {"run": path, "held_out_vs_all_whites": {"ap": M.ap(held[keep].astype(int), s[keep]),
                                                                 "roc_auc": M.roc_auc(held[keep].astype(int), s[keep]),
                                                                 "recall_at_threshold": float((s[held] >= t).mean()),
                                                                 "base_rate": float(held[keep].mean())},
                         "rest_of_test": {"ap": M.ap(y[rest], s[rest]), "roc_auc": M.roc_auc(y[rest], s[rest])}}
        row["ap_change_on_held_out"] = (row["held_out_model"]["held_out_vs_all_whites"]["ap"]
                                        - row["full_model"]["held_out_vs_all_whites"]["ap"])
        row["recall_change_on_held_out"] = (row["held_out_model"]["held_out_vs_all_whites"]["recall_at_threshold"]
                                            - row["full_model"]["held_out_vs_all_whites"]["recall_at_threshold"])
        fams = Counter(M.families([test_raw[i] for i in np.flatnonzero(held)]).tolist())
        row["held_out_families"] = dict(fams.most_common(8))
        out["runs"][run_id] = row
        h, f = row["held_out_model"]["held_out_vs_all_whites"], row["full_model"]["held_out_vs_all_whites"]
        print(f"{run_id:34s} n {int(held.sum()):5d}  AP {h['ap']:.3f} vs full {f['ap']:.3f} ({row['ap_change_on_held_out']:+.3f})  "
              f"recall {h['recall_at_threshold']:.3f} vs {f['recall_at_threshold']:.3f}")
    return out


def exclusion_rows(meta, test_names, test_raw):
    """Headline metrics from stored predictions with Real-CATS or Conti graphs removed from test."""
    source, sources = meta.col("source", test_names), meta.col("source_set", test_names)
    y = np.array([r != WHITE for r in test_raw], dtype=int)
    raw = np.array(test_raw, dtype=object)
    variants = {
        "all": np.ones(len(y), bool),
        "without_realcats_anomalies (precedence)": ~((y == 1) & (source == "realcats")),
        "without_realcats_anomalies_and_whites": ~(source == "realcats"),
        "without_any_realcats_named_anomaly (membership)": ~((y == 1) & np.array(["a:realcats" in s for s in sources])),
        "without_ransomwhereConti (15)": raw != "ransomwhereConti",
    }
    data = R.split_data("test", test_names, test_raw, R.load_graph_meta("runs/graph_meta.npz"), ())
    out = {}
    for spec in REFERENCE:
        model = R.ensemble_model(spec, "legacy") if spec["kind"] == "ensemble" else R.single_model(spec)
        rows = {}
        for name, keep in variants.items():
            sub = R.SplitData("test", [n for n, k in zip(test_names, keep) if k], list(raw[keep]),
                              data.year_med[keep], data.no_overlap[keep], data.white_kind[keep])
            pm = R.point_metrics(sub, model.scores["test"][keep], model.threshold, model.review_threshold)
            rows[name] = {"graphs": pm["graphs"], "anomalies": pm["anomalies"], "ap": pm["ap"], "roc_auc": pm["roc_auc"],
                          "era_neutral_ap": pm["era_neutral"]["average_precision"], "ap_without_cerber_locky": pm["ap_without_dominant"],
                          "macro_family_ap": pm["macro_family_ap"], "no_overlap_ap": pm["no_overlap"]["ap"],
                          "precision": pm["at_threshold"]["precision"], "recall": pm["at_threshold"]["recall"],
                          "false_alarm_rate": pm["at_threshold"]["false_alarm_rate"]}
        out[spec["id"]] = rows
        print(spec["id"], {k: round(v["ap"], 4) for k, v in rows.items()})
    return out


def main(out_gen, out_loso):
    meta = Meta()
    manifest = json.loads(MANIFEST.read_text())
    ref = R.load_scores(f"{FULL['v3']}/scores_test.npz")
    names, raw = ref["names"], ref["labels"]
    gen = forward(meta, manifest, names, raw)
    Path(out_gen).write_text(json.dumps(gen, indent=1))
    lo = loso(meta, manifest, names, raw)
    lo["exclusion_only"] = exclusion_rows(meta, names, raw)
    Path(out_loso).write_text(json.dumps(lo, indent=1))


if __name__ == "__main__":
    main(*(sys.argv[1:3] if len(sys.argv) > 2 else ("reports/generalisation.json", "reports/loso.json")))

"""Real numbers behind the charts of the "Paper notes" doc, from cached test scores only (no dataset drive needed).

usage: python report/paper_notes_data.py report/paper_notes_data.json
"""
import json
import logging
import sys
from collections import Counter

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

sys.path.insert(0, ".")
from evaluation.ensemble import member_scores
from evaluation.families import WHITE, family_of

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("figures")
config = json.load(open("models/ensemble/ensemble_v8_nc_replace.json"))
result = json.load(open("data/models/v8/ensemble/e_8_1/result.json"))
members = {m["name"]: m for m in config["members"]}

names, labels, _ = member_scores(members["gine_nc"], "test", logger)
position = {n: i for i, n in enumerate(names)}
y = np.array([l != WHITE for l in labels], dtype=int)
families = np.array([family_of(l) for l in labels])


def aligned(path):
    z = np.load(path)
    out = np.empty(len(names))
    out[[position[n] for n in z["names"].tolist()]] = z["scores"]
    return out


def member(name):
    n, _, s = member_scores(members[name], "test", logger)
    assert n == names
    return np.asarray(s, dtype=float), result["members"][name]["test"]["at_threshold"]["threshold"]


models = {
    "Tabular v1": member("tabular"),
    "Tabular v5": member("tabular_f5"),
    "GINE": member("gine_nc"),
    "SAGE+AE": member("sage_autoencoder_nc"),
    "Ensemble before v8": (aligned("data/models/v7/ensemble/e_7_0/scores_test.npz"),
                           json.load(open("data/models/v7/ensemble/e_7_0/result.json"))["threshold"]),
    "Best ensemble": (aligned("data/models/v8/ensemble/e_8_1/scores_test.npz"), result["threshold"]),
}
out = {"n": int(len(y)), "anomalies": int(y.sum()), "whites": int((1 - y).sum())}

out["confusion"] = []
for name, (s, t) in models.items():
    flag = s >= t
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn, tn = int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
    out["confusion"].append({"model": name, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                             "ap": round(float(average_precision_score(y, s)), 4), "auc": round(float(roc_auc_score(y, s)), 4)})

curve_models = ["Tabular v1", "Tabular v5", "GINE", "SAGE+AE", "Best ensemble"]
out["pr"], out["roc"] = [], []
for name in curve_models:
    s = models[name][0]
    precision, recall, _ = precision_recall_curve(y, s)
    for r in np.round(np.arange(0.05, 1.0001, 0.05), 2):
        out["pr"].append({"model": name, "recall": float(r), "precision": round(float(precision[recall >= r].max()), 4)})
    fpr, tpr, _ = roc_curve(y, s)
    for f in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
        out["roc"].append({"model": name, "fpr": f, "tpr": round(float(tpr[fpr <= f].max()), 4)})

counts = Counter(families[y == 1])
out["family"] = []
for family, n in counts.most_common(12):
    m = families == family
    for name in ("Tabular v5", "GINE", "Best ensemble"):
        s, t = models[name]
        out["family"].append({"family": family, "n": int(n), "model": name, "recall": round(float((s[m] >= t).mean()), 4)})

s, t = models["Best ensemble"]
edges = np.linspace(0, 1, 21)
hw, _ = np.histogram(s[y == 0], bins=edges)
ha, _ = np.histogram(s[y == 1], bins=edges)
out["hist"] = [{"lo": round(float(edges[i]), 2), "whites": int(hw[i]), "anomalies": int(ha[i])} for i in range(20)]
out["thresholds"] = {"flag": round(result["threshold"], 4), "review": round(result["review_band"]["test"]["review_threshold"], 4)}

json.dump(out, open(sys.argv[1], "w"), indent=1)
for row in out["confusion"]:
    print(row)
print("thresholds", out["thresholds"])
for name in curve_models:
    print(name, "PR", [r["precision"] for r in out["pr"] if r["model"] == name])
for name in curve_models:
    print(name, "ROC", [r["tpr"] for r in out["roc"] if r["model"] == name])
for family, n in counts.most_common(12):
    print(f"{family:22s} n {n:5d}", {r["model"]: r["recall"] for r in out["family"] if r["family"] == family})
print("hist whites", [h["whites"] for h in out["hist"]])
print("hist anomalies", [h["anomalies"] for h in out["hist"]])

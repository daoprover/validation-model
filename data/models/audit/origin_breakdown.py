"""Ensemble e_4_0 test scores broken down by graph origin: in split_v3 or new in split_v4,
white sample batch, and anomaly label source. Read-only; writes origin_breakdown_e_4_0.json."""
import json, os, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
os.chdir("/home/sempai/Projects/validation-model"); sys.path.insert(0, ".")
from sklearn.metrics import average_precision_score, roc_auc_score
from evaluation.families import source_of, family_of, category_of

ens = np.load("data/models/v5/ensemble/e_4_0/scores_test.npz")
mem = np.load("data/models/v5/sage_autoencoder/v_8_0/scores_test.npz")
names, scores = list(ens["names"]), ens["scores"]
assert list(mem["names"]) == names
labels = list(mem["labels"])
thr = json.load(open("data/models/v5/ensemble/e_4_0/result.json"))["threshold"]
y = np.array([l != "white" for l in labels]); flag = scores >= thr

v3 = set()
for s in ("train", "valid", "test"):
    v3 |= {f[:-5] for f in os.listdir(f"data/assets/v2/split_v3/{s}") if f.endswith(".gexf")}
batch = {}
A = Path("data/assets/v2")
for p in [A/"scan/white_addresses.json", *sorted(A.glob("scan_topup*/white_*.json")), *sorted(A.glob("scan_topup*/provider_white_*.json"))]:
    name = "scan" if p.parent.name == "scan" else p.stem
    for a in json.loads(p.read_text())["addresses"]:
        batch.setdefault(a, name)
new = np.array([n not in v3 for n in names])

def stats(mask_pos, mask_neg):
    m = mask_pos | mask_neg
    yy, ss = y[m], scores[m]
    out = {"anomalies": int(mask_pos.sum()), "whites": int(mask_neg.sum())}
    if 0 < yy.sum() < len(yy):
        out.update(roc_auc=round(roc_auc_score(yy, ss), 4), ap=round(average_precision_score(yy, ss), 4))
    if mask_pos.sum(): out["recall"] = round(float(flag[mask_pos].mean()), 4)
    if mask_neg.sum(): out["false_alarm_rate"] = round(float(flag[mask_neg].mean()), 4); out["false_alarms"] = int(flag[mask_neg].sum())
    return out

pos, neg = y, ~y
res = {"threshold": thr,
       "all": stats(pos, neg),
       "old_graphs_only": stats(pos & ~new, neg & ~new),
       "new_graphs_only": stats(pos & new, neg & new),
       "all_anomalies_vs_old_whites": stats(pos, neg & ~new),
       "all_anomalies_vs_new_whites": stats(pos, neg & new),
       "new_anomalies_vs_all_whites": stats(pos & new, neg),
       "old_anomalies_vs_all_whites": stats(pos & ~new, neg)}
wb = np.array([batch.get(n, "unknown") if not yy else "" for n, yy in zip(names, y)])
res["whites_by_batch"] = {b: {"new_in_v4": int((neg & new & (wb == b)).sum()), **stats(pos, neg & (wb == b))}
                          for b in sorted(set(wb[neg]))}
src = np.array([source_of(l) for l in labels])
res["anomalies_by_source"] = {s: {"new_in_v4": int((pos & new & (src == s)).sum()), **stats(pos & (src == s), neg)}
                              for s in sorted(set(src[pos]))}
cat = np.array([category_of(l) if l != "white" else "white" for l in labels])
res["anomalies_by_category"] = {c: {"new_in_v4": int((pos & new & (cat == c)).sum()), **stats(pos & (cat == c), neg)}
                                for c in sorted(set(cat[pos]))}
fam = np.array([family_of(l) for l in labels])
newfam = Counter(fam[pos & new]); oldfam = Counter(fam[pos & ~new])
res["families_only_new_in_v4"] = {f: stats(pos & (fam == f), neg) for f, n in newfam.most_common() if f not in oldfam and n >= 10}
Path("data/models/audit/origin_breakdown_e_4_0.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))

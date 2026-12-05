"""e_4_0 false alarms on the labelled hard whites (data/external/hard_whites_v3.json) by white category."""
import json, os
import numpy as np
from collections import Counter
os.chdir("/home/sempai/Projects/validation-model")
from sklearn.metrics import average_precision_score
ens = np.load("data/models/v5/ensemble/e_4_0/scores_test.npz"); mem = np.load("data/models/v5/sage_autoencoder/v_8_0/scores_test.npz")
names, s, labels = list(ens["names"]), ens["scores"], list(mem["labels"])
thr = json.load(open("data/models/v5/ensemble/e_4_0/result.json"))["threshold"]
y = np.array([l != "white" for l in labels])
hw = {r["address"]: r for r in json.load(open("data/external/hard_whites_v3.json"))["labels"]}
cat = np.array([hw[n]["white_category"] if (not yy and n in hw) else ("anomaly" if yy else "random_white") for n, yy in zip(names, y)])
src = np.array([hw[n]["source"] if (not yy and n in hw) else "" for n, yy in zip(names, y)])
out = {}
for c in sorted(set(cat)):
    if c == "anomaly": continue
    m = cat == c
    mm = m | y
    out[c] = {"whites": int(m.sum()), "false_alarms": int((s[m] >= thr).sum()), "false_alarm_rate": round(float((s[m] >= thr).mean()), 4),
              "median_score": round(float(np.median(s[m])), 4), "score_p99": round(float(np.quantile(s[m], 0.99)), 4),
              "ap_all_anomalies_vs_these": round(average_precision_score(y[mm], s[mm]), 4),
              "sources": dict(Counter(src[m]))}
    ent = Counter(hw[n].get("entity") for n in np.array(names)[m & (s >= thr)] if n in hw)
    if ent: out[c]["false_alarm_entities"] = dict(ent.most_common(8))
json.dump(out, open("data/models/audit/hard_white_breakdown_e_4_0.json", "w"), indent=1)
for c, v in out.items(): print(f"{c:24s}", v)
# how many hard whites were in train/valid at all
cnt = Counter()
for sp in ("train", "valid", "test"):
    fs = {f[:-5] for f in os.listdir(f"data/assets/v2/split_v4/{sp}")}
    cnt.update({(sp, hw[a]["white_category"]) for a in fs & hw.keys()} and Counter(hw[a]["white_category"] for a in fs & hw.keys()) and {})
    print(sp, dict(Counter(hw[a]["white_category"] for a in fs & hw.keys())))

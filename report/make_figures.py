"""Figures for the v_4_0 results report. Run from the repository root."""
import collections
import json
import os
import pickle
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)

# Reference palette (light), dataviz skill
S1, S2, S3, S4, S5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, GRID, SURF, NEUTRAL = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#b9b8b2"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.titlelocation": "left",
    "axes.titleweight": "bold", "axes.titlesize": 12.5, "axes.titlecolor": INK, "legend.frameon": False,
})


def title(fig, main, sub):
    fig.text(0.012, 0.975, main, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.012, 0.915, sub, ha="left", va="top", fontsize=10, color=INK2)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200)
    plt.close(fig)


index = pickle.load(open("data/assets/v2/cache/v1_fanout100_seed42/index.pkl", "rb"))
meta = {key[0]: value for key, value in index.items()}


def family(label):
    name = re.sub(r"^(princeton|montreal|padua|ransomwhere)", "", label)
    return "Unlabeled (Ransomwhere)" if name == "Unlabeled" else name


# ---------- Fig 1: anomaly composition ----------
counts = collections.Counter(family(v["label"]) for v in meta.values() if v["label"] != "white")
total = sum(counts.values())
top = counts.most_common(8)
other = total - sum(n for _, n in top)
rows = top + [(f"{len(counts) - 8} other families", other)]
fig, ax = plt.subplots(figsize=(8, 4.6))
fig.subplots_adjust(left=0.29, right=0.9, top=0.8, bottom=0.1)
names = [r[0] for r in rows][::-1]
vals = [r[1] for r in rows][::-1]
colors = [S1 if n in ("Cerber", "Locky") else NEUTRAL for n in names]
bars = ax.barh(names, vals, color=colors, height=0.62)
for b, v in zip(bars, vals):
    ax.text(b.get_width() + 120, b.get_y() + b.get_height() / 2, f"{v:,}  ({v / total:.0%})" if v / total >= 0.005 else f"{v:,}  (<1%)", va="center",
            fontsize=9.5, color=INK2)
ax.set_xlim(0, max(vals) * 1.28)
ax.xaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.set_xlabel("anomaly graphs")
share = (counts["Cerber"] + counts["Locky"]) / total
title(fig, f"Two families, Cerber and Locky, are {share:.0%} of all {total:,} anomaly graphs",
      "Anomaly graphs per ransomware family, all splits (BitcoinHeist + Ransomwhere labels)")
save(fig, "fig1_family_composition.png")

# ---------- Fig 2: family share per split ----------
groups = [("Cerber", S1), ("Locky", S2), ("CryptoWall", S3), ("CryptoLocker + CryptXXX", S4), ("all other families", NEUTRAL)]


def group_of(fam):
    if fam in ("Cerber", "Locky", "CryptoWall"):
        return fam
    if fam in ("CryptoLocker", "CryptXXX"):
        return "CryptoLocker + CryptXXX"
    return "all other families"


split_counts = {}
for split in ("train", "valid", "test"):
    c = collections.Counter()
    for f in os.listdir(f"data/assets/v2/split_all/{split}"):
        label = meta[f[:-5]]["label"]
        if label != "white":
            c[group_of(family(label))] += 1
    split_counts[split] = c
fig, ax = plt.subplots(figsize=(8.8, 3.6))
fig.subplots_adjust(left=0.2, right=0.97, top=0.72, bottom=0.2)
ylabels = []
for i, split in enumerate(("test", "valid", "train")):
    c = split_counts[split]
    n = sum(c.values())
    ylabels.append(f"{split}  (n = {n:,})")
    left = 0
    for g, color in groups:
        w = c[g] / n
        ax.barh(i, w, left=left, color=color, height=0.6, edgecolor=SURF, linewidth=2)
        if w >= 0.06:
            ax.text(left + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=9.5,
                    color="white" if color in (S1, S2) else INK)
        left += w
ax.set_yticks(range(3), ylabels)
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
handles = [matplotlib.patches.Patch(color=c, label=g) for g, c in groups]
ax.legend(handles=handles, ncol=5, loc="lower left", bbox_to_anchor=(-0.2, -0.36), fontsize=9, handlelength=1.2,
          columnspacing=1.2)
t = split_counts["test"]
test_share = (t["Cerber"] + t["Locky"]) / sum(t.values())
title(fig, f"Test anomalies are {test_share:.0%} Cerber + Locky; CryptoLocker and CryptXXX are not tested",
      "Share of anomaly graphs per family group in each split (split_all, grouped by shared transactions)")
save(fig, "fig2_split_composition.png")

# ---------- Fig 3: headline AP vs AP without Cerber+Locky vs macro AP ----------
models = [("GAT", "gat"), ("GraphSAGE", "sage"), ("SAGE + AE", "sage_autoencoder"), ("GCN", "gcn")]
ap, ap_wo, macro = [], [], []
for _, m in models:
    txt = open(f"data/models/{m}/test_v_4_0_families.log").read()
    txt = re.sub(r"\s+", " ", txt)
    ap.append(float(re.search(r"AP ([\d.]+) \| without", txt).group(1)))
    ap_wo.append(float(re.search(r"without Cerber\+Locky ([\d.]+)", txt).group(1)))
    macro.append(float(re.search(r"macro AP ([\d.]+)", txt).group(1)))
tab = json.load(open("data/models/tabular/v_4_0/result.json"))["test_families"]
models.append(("Tabular GBM", "tabular"))
ap.append(tab["ap"]); ap_wo.append(tab["ap_without_dominant"]); macro.append(tab["macro_ap"])
fig, ax = plt.subplots(figsize=(8, 4.4))
fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.2)
x = np.arange(len(models))
w = 0.26
series = [(ap, "test AP (as reported)", S1), (macro, "macro AP over families (n >= 5)", S3),
          (ap_wo, "AP without Cerber + Locky", S2)]
for k, (vals, label, color) in enumerate(series):
    bars = ax.bar(x + (k - 1) * w, vals, w - 0.03, color=color, label=label)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=8.5, color=INK2)
ax.set_xticks(x, [m[0] for m in models])
ax.set_ylim(0, 1.08)
ax.set_ylabel("average precision")
ax.yaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(-0.02, -0.28), fontsize=9)
title(fig, f"Test AP of {min(ap):.2f}-{max(ap):.2f} falls to {min(ap_wo):.2f}-{max(ap_wo):.2f} once Cerber and Locky are removed",
      "Run v_4_0, test split: 2,510 anomaly and 14,148 white graphs")
save(fig, "fig3_ap_vs_without_dominant.png")

# ---------- Fig 4: per-family recall heatmap ----------
fams = ["Cerber", "Locky", "CryptoWall", "ransomwhereUnlabeled", "Conti", "SamSam"]
fam_n = {}
grid = []
for name, m in models[:-1]:
    lines = open(f"data/models/{m}/test_v_4_0_families.log").read().splitlines()
    lines = [re.sub(r"\s+\S+\.py:\d+\s*$", "", re.sub(r"^\s*(\[[\d:]+\])?\s*(INFO|DEBUG)?\s*", "", l)).strip() for l in lines]
    rec = {}
    for i, l in enumerate(lines):
        mm = re.match(r"^([A-Za-z0-9]+)\s+(\d+)\s+([\d.]+)$", l)
        if mm:
            rec[mm.group(1)] = float(mm.group(3)); fam_n[mm.group(1)] = int(mm.group(2))
    grid.append([rec[f] for f in fams])
grid.append([tab["per_family"][f]["recall"] for f in fams])
grid = np.array(grid)
fig, ax = plt.subplots(figsize=(8, 4.2))
fig.subplots_adjust(left=0.16, right=0.98, top=0.76, bottom=0.12)
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#eef4fc", "#9cc0ee", S1, "#123d73"])
ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
for i in range(grid.shape[0]):
    for j in range(grid.shape[1]):
        v = grid[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10, color="white" if v > 0.55 else INK)
labels = [("Unlabeled" if f == "ransomwhereUnlabeled" else f) + f"\nn = {fam_n[f]:,}" for f in fams]
ax.set_xticks(range(len(fams)), labels, fontsize=9.5)
ax.set_yticks(range(len(models)), [m[0] for m in models])
ax.tick_params(which="both", length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-0.5, len(fams)), minor=True)
ax.set_yticks(np.arange(-0.5, len(models)), minor=True)
ax.grid(which="minor", color=SURF, lw=2)
ax.xaxis.tick_top()
title(fig, "Recall is near 1.0 only on Cerber and Locky; on smaller families it collapses",
      "Anomaly recall per family on the test split at each model's tuned threshold (families with n >= 5)")
fig.subplots_adjust(top=0.68)
save(fig, "fig4_family_recall.png")

# ---------- Fig 5: family hold-out (tabular) ----------
ho = json.load(open("data/models/tabular/v_4_0_holdout_summary.json"))["groups"]
names = {"Cerber": "Cerber", "Locky": "Locky", "CryptoWall": "CryptoWall +\nCryptoLocker +\nCryptXXX",
         "source:ransomwhere": "Ransomwhere\n(except Locky)"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
fig.subplots_adjust(left=0.07, right=0.95, top=0.76, bottom=0.25, wspace=0.42)
x = np.arange(len(ho))
seen = [g["seen_test_ap"] for g in ho]
held = [g["held_out_ap"] for g in ho]
base = [g["held_out_base_rate"] for g in ho]
recall = [g["held_out_recall"] for g in ho]
lab = [names[g["group"][0]] for g in ho]
b1 = a1.bar(x - 0.19, seen, 0.36, color=S1, label="AP, families seen in training")
b2 = a1.bar(x + 0.19, held, 0.36, color=S2, label="AP, held-out family")
for i, v in enumerate(base):
    a1.plot([x[i] + 0.01, x[i] + 0.37], [v, v], color=INK, lw=1.5, ls=(0, (2, 1.5)))
a1.plot([], [], color=INK, lw=1.5, ls=(0, (2, 1.5)), label="chance level (held-out share)")
for bars, vals in ((b1, seen), (b2, held)):
    for b, v in zip(bars, vals):
        a1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=8.5, color=INK2)
a1.set_xticks(x, lab, fontsize=8.5)
a1.set_ylim(0, 1.08)
a1.set_ylabel("average precision")
a1.yaxis.grid(True, color=GRID, lw=0.8); a1.set_axisbelow(True)
a1.legend(loc="lower left", bbox_to_anchor=(-0.02, -0.42), ncol=2, fontsize=8.5)
a2.barh(np.arange(len(ho))[::-1], recall, color=S2, height=0.55)
for i, v in enumerate(recall):
    a2.text(v + 0.01, len(ho) - 1 - i, f"{v:.0%}", va="center", fontsize=9, color=INK2)
a2.set_yticks(np.arange(len(ho))[::-1], ["Cerber", "Locky", "CryptoWall +2", "Ransomwhere"], fontsize=8.5)
a2.set_xlim(0, 1)
a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
a2.set_title("Recall of the held-out family", fontsize=10.5, color=INK, loc="left")
a2.xaxis.grid(True, color=GRID, lw=0.8); a2.set_axisbelow(True)
title(fig, f"Trained without Cerber, the model catches {recall[0]:.0%} of Cerber addresses",
      "Family hold-out, tabular baseline (v_4_0): each group is removed from training and scored separately")
save(fig, "fig5_family_holdout.png")

# ---------- Fig 6: graph size per family ----------
by = collections.defaultdict(list)
for v in meta.values():
    f = "white" if v["label"] == "white" else family(v["label"])
    by[f].append(v["full_nodes"])
show = [("white", NEUTRAL), ("Cerber", S1), ("Locky", S2), ("CryptoWall", S3)]
fig, ax = plt.subplots(figsize=(8, 4.2))
fig.subplots_adjust(left=0.09, right=0.98, top=0.78, bottom=0.14)
bins = np.logspace(0, 5.5, 45)
for name, color in show:
    vals = np.array(by[name])
    hist, edges = np.histogram(vals, bins=bins)
    ax.step(edges[:-1], hist / len(vals), where="post", color=color, lw=2,
            label=f"{name} (n = {len(vals):,}, median {int(np.median(vals))} nodes)")
ax.set_xscale("log")
ax.set_xlabel("nodes per graph (log scale)")
ax.set_ylabel("share of the family's graphs")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.legend(fontsize=9)
cerber = np.array(by["Cerber"])
mode = collections.Counter(cerber).most_common(1)[0]
title(fig, f"{mode[1] / len(cerber):.0%} of Cerber graphs have exactly {mode[0]} nodes: one payment pattern, repeated",
      "Distribution of graph size per family, all splits")
save(fig, "fig6_graph_size.png")

# ---------- Fig 7: validation AP per epoch ----------
fig, ax = plt.subplots(figsize=(8, 4))
fig.subplots_adjust(left=0.09, right=0.98, top=0.78, bottom=0.14)
for (name, m), color in zip(models[:-1], (S1, S2, S3, S4)):
    hist = [json.loads(l) for l in open(f"data/models/{m}/v_4_0/history.jsonl")]
    ep = [h["epoch"] + 1 for h in hist]
    va = [h["val_average_precision"] for h in hist]
    ax.plot(ep, va, color=color, lw=2, label=name)
ax.set_ylim(0.85, 1.0)
ax.legend(loc="lower right", ncol=4, fontsize=9)
ax.set_xlabel("epoch")
ax.set_ylabel("validation AP")
ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
title(fig, "Validation AP reaches 0.93-0.95 by epoch 2 and ends near 0.98",
      "Validation average precision per epoch, run v_4_0 (validation anomalies are 86% Cerber + Locky)")
save(fig, "fig7_validation_curves.png")

json.dump({s: dict(c) for s, c in split_counts.items()}, open(os.path.join(OUT, "split_family_counts.json"), "w"), indent=1)
print("ok", sorted(os.listdir(OUT)))

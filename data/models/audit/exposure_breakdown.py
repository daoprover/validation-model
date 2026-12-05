"""Does target exposure inflate v3 test scores?

Flags every test graph whose target address is an address node of some train
graph (raw GEXF scan, pruning ignored: an upper bound), saves the flags, then
compares ensemble e_2_0 and member metrics on exposed vs unexposed test graphs.
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, "/home/sempai/Projects/validation-model")
from evaluation.audit import address_key, address_node_keys  # noqa: E402
from utils.labels import binary_label  # noqa: E402

ROOT = Path("data/assets/v2/split_v3")
OUT = Path("data/models/audit")
FLAGS = OUT / "test_exposure_flags.npz"


def scan():
    test = sorted(p.stem for p in (ROOT / "test").glob("*.gexf"))
    targets = np.array([address_key(f"address:{name}") for name in test], dtype=np.uint64)
    order = np.argsort(targets)
    sorted_targets = targets[order]
    hit = np.zeros(len(test), dtype=bool)
    train = sorted((ROOT / "train").glob("*.gexf"))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for done, keys in enumerate(pool.map(address_node_keys, train, chunksize=64), 1):
            pos = np.searchsorted(sorted_targets, keys)
            inside = pos < len(sorted_targets)
            pos, keys = pos[inside], keys[inside]
            hit[order[pos[sorted_targets[pos] == keys]]] = True
            if done % 20000 == 0:
                print(f"scanned {done}/{len(train)} train graphs", flush=True)
    np.savez(FLAGS, names=np.array(test), exposed=hit)
    return dict(zip(test, hit))


def metrics(y, s):
    if y.min() == y.max():
        return None
    return {"n": int(len(y)), "anomalies": int(y.sum()), "roc_auc": round(float(roc_auc_score(y, s)), 4),
            "ap": round(float(average_precision_score(y, s)), 4)}


def main():
    if FLAGS.exists():
        stored = np.load(FLAGS)
        flags = dict(zip(stored["names"], stored["exposed"]))
    else:
        flags = scan()
    runs = {"stacked e_2_0": "data/models/v3/ensemble/e_2_0/scores_test.npz",
            "sage_autoencoder_f2": "data/models/v3/sage_autoencoder/v_6_1/scores_test.npz",
            "gine_f2": "data/models/v3/gine/v_6_1/scores_test.npz",
            "tabular_f2": "data/models/v3/tabular/v_6_1/scores_test.npz"}
    member = np.load(runs["tabular_f2"], allow_pickle=False)
    labels = dict(zip(member["names"], member["labels"]))
    result = {}
    for name, path in runs.items():
        data = np.load(path, allow_pickle=False)
        names = list(data["names"])
        y = np.array([binary_label(labels[n]) == "anomaly" for n in names], dtype=int)
        exposed = np.array([bool(flags[n]) for n in names])
        s = data["scores"]
        row = {"all": metrics(y, s), "exposed": metrics(y[exposed], s[exposed]),
               "unexposed": metrics(y[~exposed], s[~exposed])}
        # Family-matched: anomalies of each family split by exposure, vs all whites (AP vs white).
        fam = {}
        raw = np.array([labels[n] for n in names])
        white = y == 0
        for family in sorted(set(raw[y == 1])):
            in_family = (raw == family)
            for tag, mask in (("exposed", exposed), ("unexposed", ~exposed)):
                sel = in_family & mask
                if sel.sum() >= 30:
                    keep = sel | white
                    fam.setdefault(family, {})[tag] = {"n": int(sel.sum()),
                                                       "ap_vs_white": round(float(average_precision_score(y[keep], s[keep])), 4),
                                                       "roc_vs_white": round(float(roc_auc_score(y[keep], s[keep])), 4)}
        row["families"] = {k: v for k, v in fam.items() if len(v) == 2}
        result[name] = row
        print(name, json.dumps({k: row[k] for k in ("all", "exposed", "unexposed")}), flush=True)
    (OUT / "exposure_breakdown.json").write_text(json.dumps(result, indent=2))
    print("done", flush=True)


if __name__ == "__main__":
    os.chdir("/home/sempai/Projects/validation-model")
    main()

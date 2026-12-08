"""Generate the CPU jobs of plan §8.4 (forward-in-time arms B/C, rolling origin, leave-one-source-out).

All runs are restrictions of split_v4: graph-name lists for train/valid, read by the w2 tree trainer
(training.train_names / valid_names). Writes
  - name lists:  data/models/paper/generalisation/lists/<run>_{train,valid}.npz
  - configs:     models/tabular/paper_gen/<run>.json   (main repo, from hyperparams_paper_v4a_exact.json)
  - job list:    runs/cpu_jobs/generalisation_w5_20261206.tsv  (scripts/cpu_batch.py format)
  - manifest:    data/models/paper/generalisation/manifest.json (definitions, counts, list SHA-256)

usage (working directory = main repository):
    python /home/sempai/Projects/vm-dev/report/generalisation_jobs.py
"""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

TEMPLATE = "models/tabular/hyperparams_paper_v4a_exact.json"
CONFIG_DIR = Path("models/tabular/paper_gen")
LIST_DIR = Path("data/models/paper/generalisation/lists")
MANIFEST = Path("data/models/paper/generalisation/manifest.json")
JOBS = Path("runs/cpu_jobs/generalisation_w5_20261206.tsv")
CLI = "/home/sempai/Projects/vm-run-w2/cli.py"
PY = "/home/sempai/miniconda3/envs/dao/bin/python"
FEATURES = "/mnt/mydrive/validation-model/paper_run/features"
GRID = {"v1": None, "v2": "wide", "v3": "wide", "v4": "wide", "v5": "wide", "v4a_exact": "wide"}
CUTS = (2020, 2021)  # C26: fixed before any score
ROLLING = (2018, 2019, 2022)


def save_list(name, ids):
    LIST_DIR.mkdir(parents=True, exist_ok=True)
    path = LIST_DIR / f"{name}.npz"
    ids = np.array(sorted(ids))
    np.savez_compressed(path, names=ids)
    return str(path), hashlib.sha256("\n".join(ids.tolist()).encode()).hexdigest()[:16], int(len(ids))


def config(run, feature_set, checkpoint_dir, train_list, valid_list):
    c = copy.deepcopy(json.loads(Path(TEMPLATE).read_text()))
    c["meta"]["version"] = run
    t = c["training"]
    t["feature_set"] = feature_set
    t["features_dir"] = FEATURES
    t["checkpoint_dir"] = checkpoint_dir
    t["family_balance"] = None
    if GRID[feature_set]:
        t["tabular_grid"] = GRID[feature_set]
    else:
        t.pop("tabular_grid", None)
    if train_list:
        t["train_names"] = train_list
    if valid_list:
        t["valid_names"] = valid_list
    c["testing"]["model_path"] = f"{checkpoint_dir}/{run}/model.pkl"
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    path = CONFIG_DIR / f"{run}.json"
    path.write_text(json.dumps(c, indent=2))
    return str(path)


def main():
    m = np.load("runs/graph_meta.npz", allow_pickle=False)
    gid, split, label = m["graph_id"], m["split"], m["label"]
    year_last, sources = m["year_last"], m["source_set"]
    source = m["source"]
    manifest = {"definitions": {
        "pre_cut_train": "split_v4 train graphs with year_last < cut + 1 (last transaction in or before the cut year)",
        "arm_B_valid": "split_v4 validation graphs with cut <= year_last < cut + 1 (latest pre-gap year)",
        "arm_C_train": "random subset of all split_v4 train graphs with the same numbers of anomalies and whites as arm B "
                       "(seed 42 + cut); validation = arm B validation",
        "late_test": "split_v4 test graphs with year_last >= cut + 1; strict: year_first >= cut + 1",
        "loso_precedence": "anomalies whose label (merge precedence) comes from source X are removed from train and validation",
        "loso_membership": "anomalies named by source X in any label table (graph_meta source_set) are removed",
        "loso_whites": "white graphs are never removed (Real-CATS exchange-customer whites stay)"},
        "runs": {}}
    jobs = []

    def add(run, feature_set, ckpt, train_ids, valid_ids, purpose, extra):
        tl, th, tn = save_list(f"{run}_train", train_ids) if train_ids is not None else (None, None, None)
        vl, vh, vn = save_list(f"{run}_valid", valid_ids) if valid_ids is not None else (None, None, None)
        cfg = config(run, feature_set, ckpt, tl, vl)
        manifest["runs"][run] = {"feature_set": feature_set, "config": cfg, "train_list": tl, "train_sha": th, "train_graphs": tn,
                                 "valid_list": vl, "valid_sha": vh, "valid_graphs": vn, "checkpoint": f"{ckpt}/{run}", **extra}
        cmd = (f"systemd-run --user --scope -q -p MemoryMax=6G -p CPUQuota=400% {PY} -W ignore {CLI} train-tabular "
               f"--hyperparams /home/sempai/Projects/validation-model/{cfg}")
        jobs.append("\t".join([f"tab_{run}_s42_20261206", "W5 §8.4", purpose, cfg, "42", f"{ckpt}/{run}", cmd]))

    train, valid = split == "train", split == "valid"
    rng_base = 42
    for cut in CUTS + ROLLING:
        pre = train & (year_last < cut + 1)
        val = valid & (year_last >= cut) & (year_last < cut + 1)
        sets = ("v1", "v2", "v3", "v4a_exact", "v4", "v5") if cut in CUTS else ("v3",)
        for fs in sets:
            run = f"fit_{fs}_c{cut}_B"
            add(run, fs, "./data/models/paper/generalisation", gid[pre], gid[val],
                f"forward-in-time arm B cut {cut} set {fs}" + (" (tip set: leaky reference)" if fs in ("v4", "v5") else ""),
                {"kind": "forward", "arm": "B", "cut": cut, "leaky_reference": fs in ("v4", "v5"),
                 "rolling_origin": cut in ROLLING})
        if cut in CUTS:
            rng = np.random.default_rng(rng_base + cut)
            n_anom, n_white = int((pre & (label == 1)).sum()), int((pre & (label == 0)).sum())
            pool_a, pool_w = np.flatnonzero(train & (label == 1)), np.flatnonzero(train & (label == 0))
            chosen = np.concatenate([rng.choice(pool_a, n_anom, replace=False), rng.choice(pool_w, n_white, replace=False)])
            for fs in ("v1", "v2", "v3", "v4a_exact"):
                run = f"fit_{fs}_c{cut}_C"
                add(run, fs, "./data/models/paper/generalisation", gid[chosen], gid[val],
                    f"forward-in-time arm C (size-matched random) cut {cut} set {fs}",
                    {"kind": "forward", "arm": "C", "cut": cut, "anomalies": n_anom, "whites": n_white})
    loso = {"ransomwhere_excl": (source == "ransomwhere",
                                 np.array([("a:ransomwhere" in s) and ("a:bitcoinheist" not in s) for s in sources])),
            "wyb": (source == "wyb", np.array(["a:wyb" in s for s in sources])),
            "realcats": (source == "realcats", np.array(["a:realcats" in s for s in sources]))}
    for name, (prec, member) in loso.items():
        for variant, mask in (("prec", prec), ("member", member)):
            if variant == "member" and np.array_equal(mask & (label == 1), prec & (label == 1)):
                manifest["definitions"][f"loso_{name}_member"] = "identical to the precedence variant (not run)"
                continue
            drop = mask & (label == 1)
            for fs in ("v3", "v4a_exact"):
                run = f"loso_{name}_{variant}_{fs}"
                add(run, fs, "./data/models/paper/loso", gid[train & ~drop], gid[valid & ~drop],
                    f"leave-one-source-out {name} ({variant}) set {fs}",
                    {"kind": "loso", "source": name, "variant": variant,
                     "removed_train_anomalies": int((train & drop).sum()), "removed_valid_anomalies": int((valid & drop).sum()),
                     "test_anomalies_of_source": int(((split == "test") & drop).sum())})
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=1))
    JOBS.write_text("\n".join(jobs) + "\n")
    print(f"{len(jobs)} jobs -> {JOBS}")
    for run, r in manifest["runs"].items():
        print(f"{run:34s} train {r['train_graphs']:7d} valid {r['valid_graphs']:6d} " +
              " ".join(f"{k}={v}" for k, v in r.items() if k in ("removed_train_anomalies", "test_anomalies_of_source")))


if __name__ == "__main__":
    main()

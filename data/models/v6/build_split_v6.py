"""split_v6: split_v4 with extra train-only graphs from the v6 top-up (scan_topup4).

- valid/ and test/ are symlinks to split_v4's, so evaluation is identical to v4/v5;
- train/ hard-links every split_v4 train graph plus the new anomaly graphs
  (co-spend neighbours and capped busy anomalies);
- a new graph sharing more than --max-overlap of its transactions with valid/test
  is left out; one sharing less is pruned of those transactions (prune.pkl =
  split_v4's map plus the new entries), exactly as balanced_split does;
- nothing in split_v4 or the raw graph dirs is modified.

Usage: python data/models/v6/build_split_v6.py [--max-overlap 0.5] [--workers 6]
"""
import argparse
import json
import os
import pickle
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from dataset.graph_cache import transaction_key
from dataset.split import _place, read_label_and_transactions
from evaluation.families import category_of

WHITE = "white"


def keyed(path):
    label, transactions = read_label_and_transactions(path)
    return label, {transaction_key(item) for item in transactions}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topup-dir", default="data/assets/v2/scan_topup4")
    parser.add_argument("--base", default="/mnt/mydrive/validation-model/v2/split_v4")
    parser.add_argument("--dest", default="/mnt/mydrive/validation-model/v2/split_v6")
    parser.add_argument("--graph-dirs", nargs="+",
                        default=["/mnt/mydrive/validation-model/v2/graphs", "data/assets/v2_ssd/graphs"])
    parser.add_argument("--cache-index", default="/mnt/mydrive/validation-model/cache_v4/v1_fanout100_seed42/index.pkl")
    parser.add_argument("--cospend-labels", default="data/external/cospend_labels_v6.json")
    parser.add_argument("--max-overlap", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    started = time.time()
    base, dest = Path(args.base), Path(args.dest)
    if dest.exists():
        raise FileExistsError(f"{dest} exists; split_v6 is built once into a new directory")

    topup = Path(args.topup_dir)
    manifest = json.loads((topup / "manifest.json").read_text())
    capped = {row[0] for row in manifest.get("capped_anomalies", [])}
    targets = {address: label for _, address, label in json.loads((topup / "targets.json").read_text())["targets"]
               if label != WHITE}
    cospend = {row["address"] for row in json.loads(Path(args.cospend_labels).read_text())["labels"]}
    in_base = {p.stem for name in ("train", "valid", "test", "excluded") for p in (base / name).iterdir()}
    new = {}
    for directory in map(Path, args.graph_dirs):
        for address in targets:
            path = directory / f"{address}.gexf"
            if address not in in_base and address not in new and path.exists():
                new[address] = path
    print(f"{len(targets)} anomaly targets, {len(new)} with a new graph", flush=True)

    with open(args.cache_index, "rb") as handle:
        index = pickle.load(handle)
    eval_keys, missing = set(), []
    for name in ("valid", "test"):
        for path in (base / name).iterdir():
            stat = path.stat()
            meta = index.get((path.stem, stat.st_size, stat.st_mtime_ns))
            if meta is None:
                missing.append(path)
            else:
                eval_keys.update(meta["transactions"].tolist())
    del index
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for _, keys in pool.map(keyed, missing, chunksize=16):
            eval_keys.update(keys)
        addresses = sorted(new)
        read = dict(zip(addresses, pool.map(keyed, [new[a] for a in addresses], chunksize=16)))
    print(f"{len(eval_keys)} valid/test transaction keys ({len(missing)} graphs read from GEXF)", flush=True)

    with open(base / "prune.pkl", "rb") as handle:
        prune = pickle.load(handle)
    added, left_out, label_mismatch = [], [], []
    for address in addresses:
        label, keys = read[address]
        if label != targets[address]:
            label_mismatch.append(address)
            continue
        overlap = eval_keys & keys
        if keys and len(overlap) / len(keys) > args.max_overlap:
            left_out.append(address)
            continue
        if overlap:
            prune[address] = np.array(sorted(overlap), dtype=np.uint64)
        added.append(address)

    dest.mkdir(parents=True)
    for name in ("valid", "test"):
        os.symlink((base / name).resolve(), dest / name)
    train = dest / "train"
    train.mkdir()
    for path in (base / "train").iterdir():
        os.link(path, train / path.name)
    for address in added:
        _place(new[address], train / f"{address}.gexf", "link")  # hard link; copy2 from another disk
    with open(dest / "prune.pkl", "wb") as handle:
        pickle.dump(prune, handle, protocol=pickle.HIGHEST_PROTOCOL)

    def origin(address):
        return "capped" if address in capped else "cospend" if address in cospend else "other"

    report = {
        "base": str(base), "topup_dir": str(topup), "max_overlap": args.max_overlap,
        "train_graphs": sum(1 for _ in train.iterdir()),
        "added": len(added), "left_out_overlap": len(left_out), "label_mismatch": len(label_mismatch),
        "pruned_new": sum(1 for a in added if a in prune),
        "added_by_origin": dict(Counter(origin(a) for a in added)),
        "added_by_origin_category": {f"{o}/{c}": n for (o, c), n in
                                     sorted(Counter((origin(a), category_of(targets[a])) for a in added).items())},
        "added_addresses": {a: [origin(a), targets[a]] for a in added},
        "left_out_addresses": left_out,
        "seconds": round(time.time() - started),
    }
    (dest / "split_v6_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("_addresses")}, indent=2))


if __name__ == "__main__":
    main()

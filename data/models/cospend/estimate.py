"""Estimate co-spend label candidates from training anomaly graphs of the weak categories."""
import json, os, pickle, sys, time
from collections import Counter
from pathlib import Path
os.chdir("/home/sempai/Projects/validation-model"); sys.path.insert(0, ".")
from evaluation.families import category_of, family_of
from index.cospend import expand

def main():
    WEAK = {"theft", "scam", "extortion", "illicit_service", "sanctions", "terrorism", "ransomware_reported"}
    index = pickle.load(open("/mnt/mydrive/validation-model/cache_v4/v1_fanout100_seed42/index.pkl", "rb"))
    label_of = {k[0]: v["label"] for k, v in index.items()}
    known = set(label_of)
    A = Path("data/assets/v2")
    for p in [A / "scan/white_addresses.json", *A.glob("scan_topup*/white_*.json"), *A.glob("scan_topup*/provider_white_*.json")]:
        known |= set(json.loads(p.read_text())["addresses"])
    for p in ("data/external/extra_labels_v2.json", "data/external/extra_labels_v3.json", "data/external/hard_whites_v3.json"):
        j = json.load(open(p)); known |= {r["address"] for r in (j["labels"] if isinstance(j, dict) else j)}
    train = [n[:-5] for n in os.listdir("data/assets/v2/split_v4/train") if n.endswith(".gexf")]
    seeds = [a for a in train if label_of.get(a, "white") != "white" and category_of(label_of[a]) in WEAK]
    print(len(train), "train graphs;", len(seeds), "weak-category anomaly seeds;", len(known), "known addresses", flush=True)
    print(Counter(category_of(label_of[a]) for a in seeds), flush=True)
    t = time.time()
    cands, skipped_seeds, tx_skipped = expand([f"data/assets/v2/split_v4/train/{a}.gexf" for a in seeds], known, workers=3)
    print(f"{time.time()-t:.0f}s; transactions skipped {dict(tx_skipped)}; seeds skipped (cluster>200) {len(skipped_seeds)}")
    print("skipped seeds by category", Counter(category_of(l) for _, l, _ in skipped_seeds))
    cat = Counter(); conflict = 0; fam = Counter()
    for addr, src in cands.items():
        cats = {category_of(l) for _, l in src}
        if len(cats) > 1: conflict += 1; continue
        c = cats.pop(); cat[c] += 1; fam[(c, family_of(src[0][1]))] += 1
    print("candidates", len(cands), "conflicting categories", conflict); print("by category", dict(cat)); print(fam.most_common(20))
    pickle.dump({"candidates": dict(cands), "skipped_seeds": skipped_seeds, "tx_skipped": dict(tx_skipped)},
                open("data/models/cospend/candidates_estimate.pkl", "wb"))


if __name__ == "__main__":
    main()

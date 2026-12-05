"""Label table of co-spend (multi-input) neighbours of weak-category train anomalies, for v6 train only.

Input: candidates_estimate.pkl from estimate.py ({address: [(seed address, seed raw label), ...]}).
- drops candidates whose seeds disagree on the label;
- keeps at most PER_SEED candidates per seed (seeded random choice), so one large
  entity cannot flood a family with near-identical graphs;
- the label is the seed's raw label (family and category unchanged); provenance
  is the "cospend" source and the seed in "detail".
Output: data/external/cospend_labels_v6.json (labels_json format of utils/label_sources.py).
"""
import json, pickle, random, sys, time
from collections import Counter, defaultdict

sys.path.insert(0, ".")
from evaluation.families import category_of, family_of

PER_SEED, SEED = 10, 42
OUT = "data/external/cospend_labels_v6.json"


def main():
    data = pickle.load(open("data/models/cospend/candidates_estimate.pkl", "rb"))
    candidates = data["candidates"]
    by_seed, conflicts = defaultdict(list), 0
    for address, seeds in candidates.items():
        if len({label for _, label in seeds}) > 1:
            conflicts += 1
            continue
        by_seed[min(seed for seed, _ in seeds)].append((address, seeds))
    rng = random.Random(SEED)
    rows = []
    for seed in sorted(by_seed):
        group = sorted(by_seed[seed])
        for address, seeds in (rng.sample(group, PER_SEED) if len(group) > PER_SEED else group):
            label = seeds[0][1]
            rows.append({"address": address, "source": "cospend",
                         "detail": f"co-input of {seed}" + (f" (+{len(seeds) - 1} more seeds)" if len(seeds) > 1 else ""),
                         "family": family_of(label), "category": category_of(label), "label": label})
    categories = Counter(row["category"] for row in rows)
    table = {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
             "sources": {"candidates": "data/models/cospend/candidates_estimate.pkl", "per_seed": PER_SEED,
                         "seed": SEED, "heuristic": "multi-input co-spend, <=50 inputs, no CoinJoin, clusters <=200"},
             "skipped": {"conflicting_labels": conflicts, "over_per_seed_cap": len(candidates) - conflicts - len(rows)},
             "categories": dict(categories), "labels": rows}
    with open(OUT, "w") as handle:
        json.dump(table, handle)
    print(len(rows), "labels;", dict(categories), table["skipped"])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Decision 0.1 / 0.3 (with clarification C28): choose the fresh-address result among the as-of ensembles.

Reads ONLY validation numbers of a harness output (revalidate.py evaluate --stacker group_oof):
    models[id]["valid_oof"]["ap"]                                   group-aware 5-fold out-of-fold validation AP
    bootstrap["valid_cluster_<col>"]["differences"]["a - b"]["ap"]  Louvain-cluster bootstrap of the difference
Test fields are never read.

Rule (fixed 2026-12-08, before the ladder output existed):
  1. Candidates: e_8_3x, e_8_4, e_8_5, e_8_6 (decision 0.1; e_8_3 on the approximate table is not eligible,
     because the exact pass succeeded and C32 requires every headline as-of network on the exact table).
  2. best = the candidate with the highest out-of-fold validation AP.
  3. A candidate c is equivalent to best if the cluster-bootstrap 95% interval of AP(best) - AP(c) on validation
     contains 0, or |AP(best) - AP(c)| <= 0.003 (C28).
  4. Among best and its equivalents, keep the one with the fewest members; a tie on member count goes to the
     higher out-of-fold validation AP.

    python report/select_fresh.py reports/results_ladder_group_oof.json [--cluster louvain_id] [--out reports/decision_0_1.json]
"""
import argparse
import json
import sys

CANDIDATES = ["e_8_3x", "e_8_4", "e_8_5", "e_8_6"]
MARGIN = 0.003


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--cluster", default="louvain_id")
    ap.add_argument("--out", default="reports/decision_0_1.json")
    a = ap.parse_args(argv)
    r = json.load(open(a.results))
    diffs = r["bootstrap"][f"valid_cluster_{a.cluster}"]["differences"]
    oof = {c: r["models"][c]["valid_oof"]["ap"] for c in CANDIDATES}
    size = {c: len(r["models"][c]["info"]["members"]) for c in CANDIDATES}
    best = max(CANDIDATES, key=oof.get)

    def interval(x, y):
        """95% interval of AP(x) - AP(y) on validation, from whichever orientation the harness stored."""
        if f"{x} - {y}" in diffs:
            d = diffs[f"{x} - {y}"]["ap"]
            return d["lo"], d["hi"]
        d = diffs[f"{y} - {x}"]["ap"]
        return -d["hi"], -d["lo"]

    rows = {}
    for c in CANDIDATES:
        delta = oof[best] - oof[c]
        lo, hi = interval(best, c) if c != best else (0.0, 0.0)
        equivalent = c == best or lo <= 0 <= hi or abs(delta) <= MARGIN
        rows[c] = {"valid_oof_ap": oof[c], "members": size[c], "delta_vs_best": delta,
                   "ci95_vs_best": [lo, hi], "equivalent_to_best": equivalent}
    pool = [c for c in CANDIDATES if rows[c]["equivalent_to_best"]]
    chosen = min(pool, key=lambda c: (size[c], -oof[c]))
    out = {"rule": __doc__.split("Rule")[1].split("python report")[0].strip(), "source": a.results,
           "cluster": a.cluster, "best_by_oof": best, "equivalent_pool": pool, "chosen": chosen, "candidates": rows}
    json.dump(out, open(a.out, "w"), indent=2)
    for c in CANDIDATES:
        x = rows[c]
        print(f"{c:7s} n={x['members']}  OOF AP {x['valid_oof_ap']:.4f}  d={x['delta_vs_best']:+.4f}  "
              f"CI [{x['ci95_vs_best'][0]:+.4f}, {x['ci95_vs_best'][1]:+.4f}]  equiv={x['equivalent_to_best']}")
    print(f"best by OOF: {best}; pool: {pool}; CHOSEN: {chosen}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

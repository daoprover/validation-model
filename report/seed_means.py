#!/usr/bin/env python3
"""Decision 0.2 headline numbers: mean ± SD over seeds 42/43/44 (n = 3) from one harness output.

Reads a ``revalidate.py evaluate`` result (all seeds scored in the same run, same stacker mode, same folds and
bootstrap draws). For each named result and each network, the three seed rows are summarised; the paired
per-seed differences of the two named results are summarised the same way. The seed-averaged ensembles
(``*_seedmean``) are reported beside them as the secondary row; they never replace the seed mean.

Validation numbers of ensembles are group-aware out-of-fold (``valid_oof``); of single networks, raw
(``valid``). Test numbers are reported, never used to choose anything.

    python report/seed_means.py reports/results_final_group_oof.json --out reports/seed_means.json
"""
import argparse
import json
import statistics

GROUPS = {
    "e_8_1": ["e_8_1", "e_8_1_s43", "e_8_1_s44"],
    "e_8_5": ["e_8_5", "e_8_5_s43", "e_8_5_s44"],
    "gine_v_12_0": ["gine_v_12_0", "gine_v_12_0_s43", "gine_v_12_0_s44"],
    "sage_ae_v_12_0": ["sage_ae_v_12_0", "sage_ae_v_12_0_s43", "sage_ae_v_12_0_s44"],
    "gine_v_12_2": ["gine_v_12_2", "gine_v_12_2_s43", "gine_v_12_2_s44"],
    "sage_ae_v_12_2": ["sage_ae_v_12_2", "sage_ae_v_12_2_s43", "sage_ae_v_12_2_s44"],
}
SEEDMEAN = {"e_8_1": "e_8_1_seedmean", "e_8_5": "e_8_5_seedmean"}
PAIRED = {"e_8_5 - e_8_1": ("e_8_5", "e_8_1"),
          "gine_v_12_2 - gine_v_12_0": ("gine_v_12_2", "gine_v_12_0"),
          "sage_ae_v_12_2 - sage_ae_v_12_0": ("sage_ae_v_12_2", "sage_ae_v_12_0")}


def fields(model, split):
    part = model["valid_oof" if split == "valid" and "valid_oof" in model else split]
    at = part["at_threshold"]
    return {"ap": part["ap"], "roc_auc": part["roc_auc"], "ap_without_dominant": part["ap_without_dominant"],
            "precision_at_threshold": at["precision"], "recall_at_threshold": at["recall"],
            "false_alarm_rate": at["false_alarm_rate"], "anomalies_at_300_false_alarms": part["anomalies_at_300_false_alarms"]}


def summarise(rows):
    out = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        out[key] = {"mean": statistics.fmean(values), "sd": statistics.stdev(values), "per_seed": values}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("results")
    parser.add_argument("--out", default="reports/seed_means.json")
    args = parser.parse_args(argv)
    models = json.load(open(args.results))["models"]
    out = {"source": args.results, "n_seeds": 3, "seeds": [42, 43, 44], "sd": "sample SD (n - 1)",
           "groups": {}, "seedmean": {}, "paired_differences": {}}
    for name, ids in GROUPS.items():
        out["groups"][name] = {split: summarise([fields(models[i], split) for i in ids]) for split in ("valid", "test")}
        out["groups"][name]["ids"] = ids
    for name, sid in SEEDMEAN.items():
        out["seedmean"][name] = {split: fields(models[sid], split) for split in ("valid", "test")}
    for label, (a, b) in PAIRED.items():
        res = {}
        for split in ("valid", "test"):
            diffs = []
            for ia, ib in zip(GROUPS[a], GROUPS[b]):
                fa, fb = fields(models[ia], split), fields(models[ib], split)
                diffs.append({k: fa[k] - fb[k] for k in ("ap", "roc_auc", "ap_without_dominant")})
            res[split] = summarise(diffs)
        out["paired_differences"][label] = res
    with open(args.out, "w") as handle:
        json.dump(out, handle, indent=1)
    for name, g in out["groups"].items():
        t, v = g["test"], g["valid"]
        print(f"{name:16s} test AP {t['ap']['mean']:.4f} ± {t['ap']['sd']:.4f}  AUC {t['roc_auc']['mean']:.4f} ± "
              f"{t['roc_auc']['sd']:.4f}  | valid AP {v['ap']['mean']:.4f} ± {v['ap']['sd']:.4f}")
    for name, s in out["seedmean"].items():
        print(f"{name + ' seedmean':16s} test AP {s['test']['ap']:.4f}  AUC {s['test']['roc_auc']:.4f}  | valid AP {s['valid']['ap']:.4f}")
    for label, d in out["paired_differences"].items():
        print(f"{label:32s} test dAP {d['test']['ap']['mean']:+.4f} ± {d['test']['ap']['sd']:.4f}  "
              f"valid dAP {d['valid']['ap']['mean']:+.4f} ± {d['valid']['ap']['sd']:.4f}")


if __name__ == "__main__":
    main()

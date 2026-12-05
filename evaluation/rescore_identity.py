"""Re-score identity check (C38): do freshly produced scores equal the stored ones?

A dev tag is used for runs only if re-scoring stored models with the new code gives
the stored per-graph scores (v_12_0 GINE validation scores and v_10_0 tree scores).

Two commands:

``produce`` (GPU queue job only: it reads the graph cache on the HDD and, for a
GNN, uses the GPU) scores one stored model on one split exactly as
``evaluation.ensemble.member_scores`` does, but writes to a NEW file and never
overwrites the stored ``scores_<split>.npz``::

    python .../evaluation/rescore_identity.py produce --queue-job \\
        --hyperparams models/gnn/gine/hyperparams_v8_nc.json --kind gnn --split valid \\
        --out /mnt/mydrive/validation-model/paper_run/rescore/gine_v_12_0_valid.npz

``compare`` (CPU, seconds) compares a fresh file with the stored one: same graph
names in the same order, same labels, and per-graph scores identical (default) or
within ``--atol``; prints and optionally writes a JSON verdict; exit code 0 = pass::

    python .../evaluation/rescore_identity.py compare --fresh <fresh.npz> \\
        --stored data/models/v8/gine/v_12_0/scores_valid.npz --out runs/checks/rescore_gine_v_12_0.json

``preset`` lists the C38 checks as (hyperparams, kind, split, stored file).
"""

import argparse
import json
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

C38_PRESET = [
    {"id": "gine_v_12_0_valid", "hyperparams": "models/gnn/gine/hyperparams_v8_nc.json", "kind": "gnn",
     "split": "valid", "stored": "data/models/v8/gine/v_12_0/scores_valid.npz"},
    {"id": "tab_v_10_0_valid", "hyperparams": "models/tabular/hyperparams_v7_f4.json", "kind": "tabular",
     "split": "valid", "stored": "data/models/v7/tabular/v_10_0/scores_valid.npz"},
    {"id": "tab_v_10_0_test", "hyperparams": "models/tabular/hyperparams_v7_f4.json", "kind": "tabular",
     "split": "test", "stored": "data/models/v7/tabular/v_10_0/scores_test.npz"},
]


def compare(fresh_path, stored_path, atol=0.0):
    """Verdict dict: IDENTICAL (bit-exact), WITHIN_TOLERANCE (max |diff| <= atol) or DIFFERENT."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    fresh, stored = np.load(fresh_path, allow_pickle=False), np.load(stored_path, allow_pickle=False)
    out = {"fresh": str(fresh_path), "stored": str(stored_path), "atol": atol,
           "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "problems": []}
    f_names, s_names = fresh["names"].tolist(), stored["names"].tolist()
    out["graphs"] = {"fresh": len(f_names), "stored": len(s_names)}
    if f_names != s_names:
        if sorted(f_names) == sorted(s_names):
            out["problems"].append("same graphs, different order")
        else:
            out["problems"].append(f"different graph sets ({len(set(f_names) ^ set(s_names))} graphs differ)")
            out["verdict"] = "DIFFERENT"
            return out
    order = {n: i for i, n in enumerate(f_names)}
    index = np.array([order[n] for n in s_names])
    if "labels" in fresh.files and "labels" in stored.files:
        if fresh["labels"][index].tolist() != stored["labels"].tolist():
            out["problems"].append("labels differ")
    f_scores = np.asarray(fresh["scores"], dtype=np.float64)[index]
    s_scores = np.asarray(stored["scores"], dtype=np.float64)
    diff = np.abs(f_scores - s_scores)
    out["max_abs_diff"] = float(diff.max()) if len(diff) else 0.0
    out["graphs_different"] = int((diff > 0).sum())
    out["graphs_beyond_atol"] = int((diff > atol).sum())
    if "labels" in stored.files:
        y = np.array([label != "white" for label in stored["labels"].tolist()], dtype=int)
        if 0 < y.sum() < len(y):
            out["ap"] = {"fresh": float(average_precision_score(y, f_scores)),
                         "stored": float(average_precision_score(y, s_scores))}
            out["roc_auc"] = {"fresh": float(roc_auc_score(y, f_scores)), "stored": float(roc_auc_score(y, s_scores))}
    if out["problems"] and "labels differ" in out["problems"]:
        out["verdict"] = "DIFFERENT"
    elif out["graphs_different"] == 0:
        out["verdict"] = "IDENTICAL"
    elif out["graphs_beyond_atol"] == 0:
        out["verdict"] = "WITHIN_TOLERANCE"
    else:
        out["verdict"] = "DIFFERENT"
    return out


def produce(hyperparams_path, kind, split, out_path, logger):  # pragma: no cover - needs data drive (and GPU)
    """Score a stored model on ``split`` like ``evaluation.ensemble.member_scores``, writing only to ``out_path``."""
    from evaluation.ensemble import _run_dir
    from models.gnn.gat.hyperparams import GatHyperParams

    out_path = Path(out_path)
    hyperparams = GatHyperParams(Path(hyperparams_path))
    stored = _run_dir(hyperparams, kind) / f"scores_{split}.npz"
    if out_path.exists() or out_path.resolve() == stored.resolve():
        raise FileExistsError(f"{out_path} exists or is the stored scores file; never overwrite stored scores")
    directory = getattr(hyperparams.dataset, split)
    if kind == "gnn":
        from models.gnn.gat.test_gat import TestGAT

        tester = TestGAT(hyperparams, logger, directory=directory, check_leakage=False)
        _, probs = tester.scores(tester.loader)
        anomaly_id = int(tester.label_encoder.transform(["anomaly"])[0])
        dataset = tester.loader.dataset
        scores = probs[:, anomaly_id]
    elif kind == "tabular":
        import pickle

        from sklearn.preprocessing import LabelEncoder

        from models.gnn.gat.train_gat import cached_dataset, graph_cache
        from models.tabular.features import feature_table

        with open(_run_dir(hyperparams, "tabular") / "model.pkl", "rb") as handle:
            model = pickle.load(handle)
        encoder = LabelEncoder().fit(["anomaly", "white"])
        dataset = cached_dataset(hyperparams, directory, encoder, logger, graph_cache(hyperparams, logger))
        scores = model.scores(feature_table(dataset, logger=logger, feature_set=getattr(model, "feature_set", "v1")))
    else:
        raise ValueError("kind must be gnn or tabular")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, names=np.array([key[0] for key in dataset.keys]), labels=np.array(list(dataset.raw_labels)),
             scores=np.asarray(scores, dtype=np.float64))
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--fresh", required=True)
    c.add_argument("--stored", required=True)
    c.add_argument("--atol", type=float, default=0.0)
    c.add_argument("--out")
    p = sub.add_parser("produce")
    p.add_argument("--hyperparams", required=True)
    p.add_argument("--kind", choices=("gnn", "tabular"), required=True)
    p.add_argument("--split", choices=("valid", "test"), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--queue-job", action="store_true", help="required: produce reads the HDD (and the GPU)")
    sub.add_parser("preset")
    args = parser.parse_args(argv)
    if args.command == "preset":
        print(json.dumps(C38_PRESET, indent=1))
        return 0
    if args.command == "produce":
        if not args.queue_job:
            parser.error("produce reads the graph cache on the HDD; run it only as a queue job (--queue-job)")
        import logging

        logging.basicConfig(level=logging.INFO)
        print(produce(args.hyperparams, args.kind, args.split, args.out, logging.getLogger("rescore")))
        return 0
    result = compare(args.fresh, args.stored, args.atol)
    text = json.dumps(result, indent=1)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
    return 0 if result["verdict"] in ("IDENTICAL", "WITHIN_TOLERANCE") else 1


if __name__ == "__main__":
    sys.exit(main())

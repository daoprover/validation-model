"""Seed-averaged ensemble: the secondary row of decision 0.2 (plan W3.1, C32).

Input: two or more ensemble configs with aligned members (same member names and kinds, in the same order), one
per seed, e.g. ``ensemble_v8_nc_replace.json`` (e_8_1, seed 42), ``..._s43.json`` and ``..._s44.json``.
For every member and split, the stored per-graph scores of the seeds are averaged in **logit** space with the
harness clip (``logit(clip(p, 1e-6))``), and the mean logit is written back as a probability (sigmoid). The
harness and ``cli ensemble`` re-apply the same clip and logit, so they recover the mean logit up to float error.

Output (nothing existing is overwritten; only stored score files are read, nothing is re-scored)::

    <out-root>/<version>_members/<member name>/scores_{valid,test}.npz   names, labels, scores, seeds
    <out-root>/<version>_members/<member name>.json                     member config resolving to that folder
    <out-root>/<version>_members/provenance.json                        source files, SHA-256, seeds
    <out-root>/ensemble_<version>.json                                  ensemble config (output_dir = <out-root>)

The stacker and the thresholds are refitted on the mean logits by the harness
(``evaluation/revalidate.py``) or by ``cli ensemble`` with this config, exactly as for any other ensemble.
This row is secondary: it never replaces the seed-mean headline (decision 0.2).

Usage (from the main repository, so ./data resolves)::

    python /home/sempai/Projects/vm-dev/scripts/seed_average.py \\
        models/ensemble/ensemble_v8_nc_replace.json models/ensemble/ensemble_v8_nc_replace_s43.json \\
        models/ensemble/ensemble_v8_nc_replace_s44.json --version e_8_1_seedmean --out-root ./data/models/v8/seedmean
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

CLIP = 1e-6
SPLITS = ("valid", "test")


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


def member_dir(member, root="."):
    """Run directory of a member, exactly as ``evaluation.ensemble._run_dir`` resolves it."""
    config = json.loads((Path(root) / member["hyperparams"]).read_text())
    if member["kind"] == "tabular":
        return Path(config["training"]["checkpoint_dir"]) / config["meta"]["version"]
    return Path(config["testing"]["model_path"]).parent


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: queue the explicit scoring job first (C20); nothing is re-scored here")
    z = np.load(path, allow_pickle=False)
    return z["names"].tolist(), z["labels"].tolist(), np.asarray(z["scores"], dtype=np.float64)


def seed_of(config_path, config, root="."):
    """Seed of an ensemble config from its member configs' ``training.seed`` (must agree)."""
    seeds = set()
    for member in config["members"]:
        seeds.add(json.loads((Path(root) / member["hyperparams"]).read_text())["training"]["seed"])
    if len(seeds) != 1:
        raise ValueError(f"{config_path}: members disagree on training.seed {sorted(seeds)}")
    return seeds.pop()


def average(config_paths, version, out_root, root="."):
    configs = [json.loads((Path(root) / p).read_text()) for p in config_paths]
    if len(configs) < 2:
        raise ValueError("need at least two seed configs")
    layout = [(m["name"], m["kind"]) for m in configs[0]["members"]]
    for path, config in zip(config_paths, configs):
        if [(m["name"], m["kind"]) for m in config["members"]] != layout:
            raise ValueError(f"{path}: members are not aligned with {config_paths[0]}")
    seeds = [seed_of(p, c, root) for p, c in zip(config_paths, configs)]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds {seeds}")

    out_root = Path(out_root)
    members_dir = out_root / f"{version}_members"
    ensemble_path = out_root / f"ensemble_{version}.json"
    if members_dir.exists() or ensemble_path.exists() or (out_root / version).exists():
        raise FileExistsError(f"{version} already exists under {out_root}; choose a new version")
    members_dir.mkdir(parents=True)

    provenance = {"version": version, "seeds": seeds, "configs": [str(p) for p in config_paths], "clip": CLIP,
                  "rule": "mean over seeds of logit(clip(p)); stored as sigmoid(mean)", "members": {},
                  "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    new_members = []
    for position, (name, kind) in enumerate(layout):
        target = members_dir / name
        target.mkdir()
        provenance["members"][name] = {}
        for split in SPLITS:
            names = labels = None
            logits, sources = [], []
            for config in configs:
                member = config["members"][position]
                path = Path(root) / member_dir(member, root) / f"scores_{split}.npz"
                n, lab, s = load(path)
                if names is None:
                    names, labels = n, lab
                elif n != names or lab != labels:
                    raise ValueError(f"{name} {split}: {path} has a different graph list or labels")
                logits.append(logit(s))
                sources.append({"file": str(path), "sha256": _sha256(path)})
            mean = np.mean(logits, axis=0)
            np.savez(target / f"scores_{split}.npz", names=np.array(names), labels=np.array(labels),
                     scores=1.0 / (1.0 + np.exp(-mean)), seeds=np.array(seeds))
            provenance["members"][name][split] = sources
        base = json.loads((Path(root) / configs[0]["members"][position]["hyperparams"]).read_text())
        base.setdefault("meta", {})["version"] = name
        base.setdefault("training", {})["checkpoint_dir"] = str(members_dir)
        base.setdefault("testing", {})["model_path"] = str(target / ("model.pkl" if kind == "tabular" else "best.pt"))
        base["meta"]["seeds"] = seeds  # training.seed is left as in the seed-42 config; it is never used here
        base["meta"]["seed_average_of"] = [c["members"][position]["hyperparams"] for c in configs]
        member_config = members_dir / f"{name}.json"
        member_config.write_text(json.dumps(base, indent=2))
        new_members.append({"name": name, "kind": kind, "hyperparams": str(member_config)})

    ensemble = {key: value for key, value in configs[0].items() if key not in ("version", "output_dir", "members")}
    ensemble.update({"version": version, "output_dir": str(out_root), "members": new_members,
                     "seed_average_of": [str(p) for p in config_paths]})
    ensemble_path.write_text(json.dumps(ensemble, indent=2))
    (members_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    return ensemble_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="+", help="aligned ensemble configs, one per seed")
    parser.add_argument("--version", required=True, help="e.g. e_8_1_seedmean")
    parser.add_argument("--out-root", required=True, help="e.g. ./data/models/v8/seedmean")
    args = parser.parse_args(argv)
    print(average(args.configs, args.version, args.out_root))
    return 0


if __name__ == "__main__":
    sys.exit(main())

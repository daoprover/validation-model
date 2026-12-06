"""Seed configs for the paper run (plan W3.1, W2.8; C13, C22, C32).

A seed config is a copy of a seed-42 config with exactly three keys changed (the pattern of the
existing ``*_s43.json`` configs, e.g. ``models/gnn/gine/hyperparams_v5_f3_s43.json``):

* ``meta.version``        -> ``<version>_s<seed>`` (a NEW run directory; existing runs are never reused)
* ``training.seed``       -> ``<seed>`` (initialisation, dropout and batch order of a GNN; the early-stopping
                             holdout and feature subsampling of a tree model)
* ``testing.model_path``  -> the same file name inside the new run directory

``dataset.seed`` is never touched: it names the graph cache (``cache_v4/v1_fanout100_seed42``,
``graph_cache.py:441``) and seeds the 100-counterparty sample that the node-chain index replays
(``graph_cache.py:148``). Changing it would point at a missing cache and misalign ``node_chain_v1.npy``.

The edit is textual (one occurrence of each value, checked), so the new file differs from its base in
exactly those three lines and keeps its formatting.

Ensemble seed configs (``--ensemble``): every member ``hyperparams`` path ``X.json`` becomes ``X_s<seed>.json``
(which must exist), ``version`` becomes ``<version>_s<seed>`` (C22: e.g. ``e_8_1_s43``).

Usage (from the repository root)::

    python scripts/make_seed_configs.py models/gnn/gine/hyperparams_v8_nc.json --seeds 43 44
    python scripts/make_seed_configs.py models/ensemble/ensemble_v8_nc_replace.json --ensemble --seeds 43 44

v5a template (after W2's exact pass has produced the seed-42 v5a configs)::

    python scripts/make_seed_configs.py models/tabular/<v5a config>.json models/tabular/<v5a fb config>.json --seeds 43 44
"""

import argparse
import json
import re
import sys
from pathlib import Path


def seed_path(path, seed):
    path = Path(path)
    return path.with_name(f"{path.stem}_s{seed}{path.suffix}")


def _replace_once(text, pattern, replacement, what):
    matches = list(re.finditer(pattern, text))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {what}, found {len(matches)}")
    m = matches[0]
    return text[:m.start()] + replacement(m) + text[m.end():]


def seed_config_text(text, seed):
    """``(new text, new run version)`` of a model config for ``seed`` (three textual edits, verified)."""
    config = json.loads(text)
    version = config["meta"]["version"]
    if re.search(r"_s\d+$", version):
        raise ValueError(f"{version} already looks like a seed run; start from the seed-42 config")
    if config["training"].get("seed") != 42:
        raise ValueError(f"base training.seed is {config['training'].get('seed')}, expected 42")
    new_version = f"{version}_s{seed}"
    model_path = config["testing"]["model_path"]
    parent, name = model_path.rsplit("/", 1)
    if parent.rsplit("/", 1)[-1] != version:
        raise ValueError(f"testing.model_path {model_path!r} is not inside the run directory {version!r}")
    new_model_path = f"{parent.rsplit('/', 1)[0]}/{new_version}/{name}"

    text = _replace_once(text, r'"version":\s*"' + re.escape(version) + '"',
                         lambda m: m.group(0).replace(version, new_version), "meta.version")
    text = _replace_once(text, r'"model_path":\s*"' + re.escape(model_path) + '"',
                         lambda m: m.group(0).replace(model_path, new_model_path), "testing.model_path")
    # training.seed: the "seed" key inside the "training" object only (dataset and white-sample seeds stay).
    start = text.index('"training"')
    end = start + _object_end(text[start:])
    block = _replace_once(text[start:end], r'"seed":\s*42\b', lambda m: m.group(0).replace("42", str(seed)),
                          "training.seed")
    text = text[:start] + block + text[end:]

    new = json.loads(text)
    expected = json.loads(json.dumps(config))
    expected["meta"]["version"] = new_version
    expected["training"]["seed"] = seed
    expected["testing"]["model_path"] = new_model_path
    if new != expected:
        raise AssertionError("textual edit changed more than the three seed keys")
    if new["dataset"].get("seed") != config["dataset"].get("seed"):
        raise AssertionError("dataset.seed changed")
    checkpoint_dir = new["training"].get("checkpoint_dir")
    if checkpoint_dir and Path(checkpoint_dir) / new_version != Path(new_model_path).parent:
        raise ValueError(f"training writes to {Path(checkpoint_dir) / new_version} but scoring reads "
                         f"{Path(new_model_path).parent}")
    return text, new_version


def _object_end(text):
    """Index just past the JSON object that starts at the first ``{`` of ``text``."""
    depth, in_string, escape = 0, False, False
    for i, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    raise ValueError("unbalanced JSON object")


def ensemble_seed_text(text, seed, root="."):
    config = json.loads(text)
    version = config["version"]
    new_version = f"{version}_s{seed}"
    for member in config["members"]:
        target = seed_path(member["hyperparams"], seed)
        if not (Path(root) / target).exists():
            raise FileNotFoundError(f"member {member['name']}: {target} does not exist (create the seed config first)")
        text = _replace_once(text, re.escape(f'"{member["hyperparams"]}"'), lambda m, t=target: f'"{t.as_posix()}"',
                             f"member path {member['hyperparams']}")
    text = _replace_once(text, r'"version":\s*"' + re.escape(version) + '"',
                         lambda m: m.group(0).replace(version, new_version), "version")
    new = json.loads(text)
    if [m["name"] for m in new["members"]] != [m["name"] for m in config["members"]]:
        raise AssertionError("member names changed")
    return text, new_version


def run_directory(config_path, root="."):
    """Run directory a model config writes to (as ``evaluation.ensemble._run_dir`` resolves it)."""
    config = json.loads(Path(config_path).read_text())
    if "members" in config:
        return Path(root) / config["output_dir"] / config["version"]
    if Path(config["testing"]["model_path"]).suffix == ".pkl" and "checkpoint_dir" in config["training"]:
        return Path(root) / config["training"]["checkpoint_dir"] / config["meta"]["version"]
    return Path(root) / Path(config["testing"]["model_path"]).parent


def make(base, seeds, ensemble=False, root=".", data_root=None, dry=False):
    """Write the seed configs of ``base``; returns ``[(path, version)]``. Never overwrites a config, never
    targets an existing run directory (checked under ``data_root``, default ``root``)."""
    base = Path(base)
    text = (Path(root) / base).read_text()
    out = []
    for seed in seeds:
        new_text, version = ensemble_seed_text(text, seed, root) if ensemble else seed_config_text(text, seed)
        target = seed_path(base, seed)
        if (Path(root) / target).exists():
            raise FileExistsError(f"{target} exists; seed configs are never overwritten")
        if not dry:
            (Path(root) / target).write_text(new_text)
            run_dir = run_directory(Path(root) / target, data_root or root)
            if run_dir.exists():
                (Path(root) / target).unlink()
                raise FileExistsError(f"{run_dir} already exists; a seed run needs a new run directory")
        out.append((str(target), version))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int, default=[43, 44])
    parser.add_argument("--ensemble", action="store_true")
    parser.add_argument("--root", default=".", help="repository root the config paths are relative to")
    parser.add_argument("--data-root", default=None,
                        help="where ./data resolves (the main repository); run directories must not exist there")
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args(argv)
    for config in args.configs:
        for path, version in make(config, args.seeds, args.ensemble, args.root, args.data_root, args.dry):
            print(f"{path}\t{version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

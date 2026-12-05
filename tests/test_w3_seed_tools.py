"""W3 tools: seed configs, seed-averaged ensemble, group-subsampled trees (plan W3.1, W3.3; C13, C22, C23, C32)."""

import copy
import gzip
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_seed_configs as msc  # noqa: E402
import seed_average as sa  # noqa: E402

LABELS = ("white", "princetonLocky", "princetonCerber", "realcatsBlackmailScam")


def _flatten(value, prefix=""):
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}{key}."))
        return out
    return {prefix[:-1]: value}


def _changed(a, b):
    fa, fb = _flatten(a), _flatten(b)
    return sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))


class RepositorySeedConfigsTest(unittest.TestCase):
    """The committed seed configs differ from their seed-42 base in exactly the three seed keys."""

    PAIRS = [("models/gnn/gine/hyperparams_v8_nc.json", "v_12_0"),
             ("models/gnn/encoder/hyperparams_v8_nc.json", "v_12_0"),
             ("models/tabular/hyperparams_v7_f4a.json", "v_10_2"),
             ("models/tabular/hyperparams_v7_f4a_fb.json", "v_10_3")]

    def test_model_seed_configs(self):
        for base_path, version in self.PAIRS:
            base = json.loads((ROOT / base_path).read_text())
            for seed in (43, 44):
                path = ROOT / msc.seed_path(base_path, seed)
                self.assertTrue(path.exists(), path)
                new = json.loads(path.read_text())
                self.assertEqual(_changed(base, new), ["meta.version", "testing.model_path", "training.seed"])
                self.assertEqual(new["meta"]["version"], f"{version}_s{seed}")
                self.assertEqual(new["training"]["seed"], seed)
                self.assertEqual(new["dataset"]["seed"], 42)  # names the cache; never a training seed
                self.assertEqual(Path(new["testing"]["model_path"]).parent.name, f"{version}_s{seed}")
                self.assertEqual(Path(new["training"]["checkpoint_dir"]) / new["meta"]["version"],
                                 Path(new["testing"]["model_path"]).parent)

    def test_ensemble_seed_configs(self):
        base = json.loads((ROOT / "models/ensemble/ensemble_v8_nc_replace.json").read_text())
        self.assertEqual(base["version"], "e_8_1")
        for seed in (43, 44):
            new = json.loads((ROOT / f"models/ensemble/ensemble_v8_nc_replace_s{seed}.json").read_text())
            self.assertEqual(new["version"], f"e_8_1_s{seed}")
            self.assertEqual([m["name"] for m in new["members"]], [m["name"] for m in base["members"]])
            for old, member in zip(base["members"], new["members"]):
                self.assertEqual(member["hyperparams"], str(msc.seed_path(old["hyperparams"], seed)))
                config = json.loads((ROOT / member["hyperparams"]).read_text())
                self.assertEqual(config["training"]["seed"], seed, member["hyperparams"])
                self.assertEqual(config["dataset"]["seed"], 42)
            self.assertEqual({k: v for k, v in new.items() if k not in ("version", "members")},
                             {k: v for k, v in base.items() if k not in ("version", "members")})


class MakeSeedConfigsTest(unittest.TestCase):
    def _base(self, root):
        config = {"meta": {"version": "v_1_0"},
                  "dataset": {"seed": 42, "extra_white_samples": [{"name": "a", "seed": 43}]},
                  "training": {"seed": 42, "checkpoint_dir": "./data/models/x"},
                  "testing": {"model_path": "./data/models/x/v_1_0/best.pt"},
                  "evaluation": {"holdout_version_prefix": "holdout"}}
        path = Path(root) / "models" / "hp.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(config, indent=2))
        return config

    def test_three_keys_only_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as root:
            base = self._base(root)
            made = msc.make("models/hp.json", [43], root=root)
            self.assertEqual(made, [("models/hp_s43.json", "v_1_0_s43")])
            new = json.loads((Path(root) / "models/hp_s43.json").read_text())
            self.assertEqual(_changed(base, new), ["meta.version", "testing.model_path", "training.seed"])
            self.assertEqual(new["dataset"]["extra_white_samples"][0]["seed"], 43)  # untouched
            with self.assertRaises(FileExistsError):
                msc.make("models/hp.json", [43], root=root)

    def test_refuses_existing_run_directory(self):
        with tempfile.TemporaryDirectory() as root:
            self._base(root)
            (Path(root) / "data/models/x/v_1_0_s44").mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                msc.make("models/hp.json", [44], root=root)
            self.assertFalse((Path(root) / "models/hp_s44.json").exists())

    def test_refuses_seed_config_as_base(self):
        with tempfile.TemporaryDirectory() as root:
            self._base(root)
            msc.make("models/hp.json", [43], root=root)
            with self.assertRaises(ValueError):
                msc.make("models/hp_s43.json", [44], root=root)

    def test_ensemble_needs_every_member_seed_config(self):
        with tempfile.TemporaryDirectory() as root:
            self._base(root)
            ensemble = {"version": "e_1_0", "output_dir": "./data/models/x/ensemble",
                        "members": [{"name": "m", "kind": "gnn", "hyperparams": "models/hp.json"}]}
            (Path(root) / "models/ens.json").write_text(json.dumps(ensemble))
            with self.assertRaises(FileNotFoundError):
                msc.make("models/ens.json", [43], ensemble=True, root=root)
            msc.make("models/hp.json", [43], root=root)
            msc.make("models/ens.json", [43], ensemble=True, root=root)
            new = json.loads((Path(root) / "models/ens_s43.json").read_text())
            self.assertEqual(new["version"], "e_1_0_s43")
            self.assertEqual(new["members"][0]["hyperparams"], "models/hp_s43.json")


class SeedAverageTest(unittest.TestCase):
    def _member(self, root, name, kind, seed, names, labels, scores):
        version = f"v_{name}_s{seed}"
        config = {"meta": {"version": version}, "dataset": {"seed": 42},
                  "training": {"seed": seed, "checkpoint_dir": "data/models"},
                  "testing": {"model_path": f"data/models/{version}/{'model.pkl' if kind == 'tabular' else 'best.pt'}"}}
        path = Path(root) / f"models/{name}_s{seed}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config))
        run = Path(root) / "data/models" / version
        run.mkdir(parents=True, exist_ok=True)
        for split in ("valid", "test"):
            np.savez(run / f"scores_{split}.npz", names=np.array(names), labels=np.array(labels),
                     scores=scores[split])
        return {"name": name, "kind": kind, "hyperparams": f"models/{name}_s{seed}.json"}

    def test_mean_logit_and_resolvable_members(self):
        rng = np.random.default_rng(0)
        names = [f"g{i}" for i in range(50)]
        labels = list(rng.choice(LABELS, size=50))
        with tempfile.TemporaryDirectory() as root:
            per_seed, configs = {}, []
            for seed in (42, 43, 44):
                members = []
                for name, kind in (("gnn", "gnn"), ("tree", "tabular")):
                    scores = {s: rng.uniform(0, 1, size=50) for s in ("valid", "test")}
                    scores["valid"][0] = 1.0  # clipped like the harness
                    per_seed[(seed, name)] = scores
                    members.append(self._member(root, name, kind, seed, names, labels, scores))
                cfg = {"version": f"e_s{seed}", "output_dir": "data/ens", "threshold_criterion": "f0.5",
                       "review_recall": 0.9, "members": members}
                (Path(root) / f"ens_s{seed}.json").write_text(json.dumps(cfg))
                configs.append(f"ens_s{seed}.json")
            out = sa.average(configs, "e_mean", Path(root) / "out", root=root)
            ensemble = json.loads(Path(out).read_text())
            self.assertEqual(ensemble["version"], "e_mean")
            self.assertEqual(ensemble["review_recall"], 0.9)
            for member in ensemble["members"]:
                directory = sa.member_dir(member)  # absolute paths inside the temporary root
                z = np.load(directory / "scores_valid.npz")
                self.assertEqual(z["names"].tolist(), names)
                self.assertEqual(z["seeds"].tolist(), [42, 43, 44])
                expected = np.mean([sa.logit(per_seed[(s, member["name"])]["valid"]) for s in (42, 43, 44)], axis=0)
                np.testing.assert_allclose(sa.logit(z["scores"]), expected, atol=1e-6)
                # the frozen ensemble code resolves the same directory
                from evaluation.ensemble import _run_dir
                from models.gnn.gat.hyperparams import GatHyperParams

                self.assertEqual(Path(_run_dir(GatHyperParams(Path(member["hyperparams"])), member["kind"])),
                                 directory)
            with self.assertRaises(FileExistsError):
                sa.average(configs, "e_mean", Path(root) / "out", root=root)

    def test_misaligned_graphs_fail(self):
        with tempfile.TemporaryDirectory() as root:
            configs = []
            for seed, names in ((42, ["a", "b"]), (43, ["b", "a"])):
                scores = {s: np.array([0.2, 0.7]) for s in ("valid", "test")}
                member = self._member(root, "gnn", "gnn", seed, names, ["white", "princetonLocky"], scores)
                (Path(root) / f"e{seed}.json").write_text(json.dumps({"version": "e", "members": [member]}))
                configs.append(f"e{seed}.json")
            with self.assertRaises(ValueError):
                sa.average(configs, "e_mean", Path(root) / "out", root=root)


class GroupSubsampleTest(unittest.TestCase):
    def _fixture(self, root, train_group_value=None):
        rng = np.random.default_rng(3)
        rows, splits = [], {"train": 400, "valid": 150, "test": 150}
        features = Path(root) / "features"
        features.mkdir()
        for split, n in splits.items():
            labels = rng.choice(LABELS, size=n, p=[0.6, 0.15, 0.15, 0.1])
            y = np.array([label != "white" for label in labels])
            x = rng.normal(size=(n, 4)) + y[:, None] * 0.8
            names = [f"{split}{i:04d}" for i in range(n)]
            np.savez(features / f"v1_{split}.npz", names=np.array(names), columns=np.array(["a", "b", "c", "d"]),
                     X=x.astype(np.float32))
            for i, name in enumerate(names):
                group = (i // 4 if split == "train" else -1) if train_group_value is None else train_group_value
                rows.append({"graph_id": name, "split": split, "raw_label": labels[i], "louvain_id": group})
        meta = Path(root) / "graph_meta.csv.gz"
        with gzip.open(meta, "wt", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        config = {"meta": {"version": "v_t"}, "dataset": {"seed": 42},
                  "training": {"seed": 42, "checkpoint_dir": str(Path(root) / "runs"), "monitor": "val_average_precision"},
                  "testing": {"model_path": str(Path(root) / "runs/v_t/model.pkl"), "threshold_criterion": "f0.5"},
                  "evaluation": {"dominant_families": ["Cerber", "Locky"], "min_family_count": 10}}
        (Path(root) / "hp.json").write_text(json.dumps(config))
        return meta, features

    def test_subsample_keeps_whole_groups_and_is_deterministic(self):
        import group_subsample_trees as gst

        with tempfile.TemporaryDirectory() as root:
            meta, features = self._fixture(root)
            argv = ["subsample", "--graph-meta", str(meta), "--features-dir", str(features), "--configs",
                    str(Path(root) / "hp.json"), "--draws", "2", "--fraction", "0.8", "--max-group-share", "0.5"]
            gst.main(argv + ["--out", str(Path(root) / "a")])
            gst.main(argv + ["--out", str(Path(root) / "b")])
            a = json.loads((Path(root) / "a/summary.json").read_text())["models"]["hp"]
            b = json.loads((Path(root) / "b/summary.json").read_text())["models"]["hp"]
            self.assertEqual(a["groups"]["groups"], 100)
            for draw_a, draw_b in zip(a["draws"], b["draws"]):
                self.assertEqual(draw_a["groups_kept"], 80)
                self.assertEqual(draw_a["train_graphs"], 320)  # whole groups of 4
                self.assertEqual(draw_a["test"], draw_b["test"])
            self.assertNotEqual(a["draws"][0]["test"], a["draws"][1]["test"])
            z = np.load(Path(root) / "a/hp/draw_0/scores_test.npz")
            self.assertEqual(len(z["names"]), 150)
            with self.assertRaises(FileExistsError):
                gst.main(argv + ["--out", str(Path(root) / "a")])

    def test_train_rows_need_groups(self):
        import group_subsample_trees as gst

        with tempfile.TemporaryDirectory() as root:
            meta, features = self._fixture(root, train_group_value=-1)
            with self.assertRaises(ValueError):
                gst.main(["subsample", "--graph-meta", str(meta), "--features-dir", str(features), "--configs",
                          str(Path(root) / "hp.json"), "--draws", "1", "--out", str(Path(root) / "o")])

    def test_full_fit_writes_a_tabular_run_directory(self):
        import group_subsample_trees as gst

        with tempfile.TemporaryDirectory() as root:
            meta, features = self._fixture(root)
            gst.main(["full", "--graph-meta", str(meta), "--features-dir", str(features), "--config",
                      str(Path(root) / "hp.json")])
            run = Path(root) / "runs/v_t"
            for name in ("model.pkl", "result.json", "scores_valid.npz", "scores_test.npz"):
                self.assertTrue((run / name).exists(), name)
            with self.assertRaises(FileExistsError):
                gst.main(["full", "--graph-meta", str(meta), "--features-dir", str(features), "--config",
                          str(Path(root) / "hp.json")])

    def test_uses_train_tabular_grid(self):
        import group_subsample_trees as gst
        from models.tabular import train_tabular

        source = Path(gst.__file__).read_text()
        self.assertIn("from models.tabular.train_tabular import GRID, GRID_WIDE, _validation_score", source)
        self.assertGreater(len(train_tabular.GRID_WIDE), len(train_tabular.GRID))


if __name__ == "__main__":
    unittest.main()

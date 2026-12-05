"""W4 baselines and controls (plan v1.1 C6-C11, C26): address projection, 2024 network, optimiser,
node-table transform plumbing, logistic regression / random forest / exported matrices / name restriction,
and the parameterised Table 16 script."""
import csv
import gzip
import importlib.util
import json
import logging
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
    __import__("torch_geometric")
    __import__("sklearn")
except ImportError:
    torch = None

ROOT = Path(__file__).parent.parent
FROZEN = Path("/home/sempai/Projects/vm-frozen")


def _transactions():
    """tx0: target + 2 others -> 40 outputs (120 pairs, capped); tx1, tx2: a -> target twice (repeated pair);
    tx3: coinbase-like (no inputs) -> target."""
    txs = [{"hash": "tx0", "time": 1_700_000_000, "fee": 300, "size": 400,
            "inputs": [{"prev_out": {"addr": "target", "value": 9_000}},
                       {"prev_out": {"addr": "in-1", "value": 7_000}},
                       {"prev_out": {"addr": "in-2", "value": 5_000}}],
            "out": [{"addr": f"out-{k}", "value": 100 + k} for k in range(40)]}]
    for i, t in ((1, 1_700_050_000), (2, 1_700_090_000)):
        txs.append({"hash": f"tx{i}", "time": t, "fee": 50 * i, "size": 200,
                    "inputs": [{"prev_out": {"addr": "a", "value": 2_000 * i}}],
                    "out": [{"addr": "target", "value": 1_500 * i}, {"addr": "change", "value": 400}]})
    txs.append({"hash": "tx3", "time": 1_700_100_000, "fee": 0, "size": 150, "inputs": [],
                "out": [{"addr": "target", "value": 50_000}]})
    return txs


@unittest.skipIf(torch is None, "PyTorch, PyG, and scikit-learn are not installed")
class AddressProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from dataset.graph_cache import build_record
        from utils.graph import GraphHelper

        cls.temporary = tempfile.TemporaryDirectory()
        path = Path(cls.temporary.name) / "target.gexf"
        helper = GraphHelper(logging.getLogger("w4-test"))
        cls.graph = helper.build_transaction_graph(_transactions())
        helper.save_transaction_graph_to_gexf(cls.graph, path, "princetonCerber")
        cls.record, _ = build_record(str(path), "target")
        cls.path = path

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def _names(self):
        from dataset.graph_cache import parse_gexf, select_nodes  # noqa: F401  (node order = file order)

        _, node_ids, _, _ = parse_gexf(str(self.path))
        return node_ids

    def test_pairs_cap_and_repeated_pairs(self):
        from dataset.graph_cache import project_address_graph

        names = self._names()
        src, dst, _ = project_address_graph(self.record, max_pairs_per_tx=100, seed=42, graph_id="target")
        pairs = [(names[s].split(":", 1)[1], names[d].split(":", 1)[1]) for s, d in zip(src, dst)]
        from_tx0 = [p for p in pairs if p[1].startswith("out-")]
        self.assertEqual(len(from_tx0), 100)  # 3 x 40 = 120 pairs capped at 100
        self.assertEqual(sum(p[0] == "target" for p in from_tx0), 40)  # every target pair kept
        self.assertEqual(pairs.count(("a", "target")), 2)  # the 2024 DiGraph kept only one
        self.assertEqual(pairs.count(("a", "change")), 2)
        self.assertEqual(len(pairs), 104)  # coinbase-like tx3 has no input, so no pair
        uncapped = project_address_graph(self.record, max_pairs_per_tx=None)[0]
        self.assertEqual(len(uncapped), 124)
        again = project_address_graph(self.record, max_pairs_per_tx=100, seed=42, graph_id="target")
        self.assertTrue(all(np.array_equal(u, v) for u, v in zip(again, (src, dst, _))))  # deterministic

    def test_thesis_data_features(self):
        from dataset.graph_cache import materialize, materialize_thesis, model_edge_dim, node_feature_dim

        data = materialize_thesis(self.record, 0, "forward", graph_id="target")
        self.assertEqual(data.x.size(1), node_feature_dim("thesis_address"))
        self.assertEqual(data.edge_attr.size(1), model_edge_dim("time_of_day", "forward", "thesis_address"))
        self.assertEqual(data.num_nodes, 3 + 40 + 2)  # target, in-1, in-2, 40 outputs, a, change
        self.assertEqual(int(data.target_mask.sum()), 1)
        self.assertEqual(data.edge_index.size(1), 104)
        # target node: fees 300 * 9000/21000 over 4 transactions; average value as the graph builder computes it
        attrs = self.graph.nodes["address:target"]
        t = int(torch.nonzero(data.target_mask))
        expected_fee = np.log1p(attrs["total_fees"] / attrs["num_transactions"])
        self.assertAlmostEqual(float(data.x[t, 0]), expected_fee, places=4)
        self.assertAlmostEqual(float(data.x[t, 1]), np.log1p(attrs["avg_transaction_value"]), places=4)
        hours = [((ts % 86400) // 3600) for ts in (1_700_000_000, 1_700_050_000, 1_700_090_000, 1_700_100_000)]
        labels = [0 if 6 <= h < 12 else 1 if 12 <= h < 18 else 2 if h >= 18 else 3 for h in hours]
        self.assertEqual(float(data.x[t, 2]), float(max(labels)))
        # edge features: amount (log), transaction fee (log), one-hot time label
        self.assertTrue(torch.allclose(data.edge_attr[:, 2:].sum(1), torch.ones(104)))
        fees = sorted(set(round(float(v), 4) for v in data.edge_attr[:, 1]))
        self.assertEqual(fees, sorted({round(float(np.log1p(f)), 4) for f in (300, 50, 100)}))
        both = materialize(self.record, 0, node_features="thesis_address", edge_direction="both")
        self.assertEqual(both.edge_index.size(1), 208)
        self.assertEqual(both.edge_attr.size(1), model_edge_dim("time_of_day", "both", "thesis_address"))

    @unittest.skipUnless((FROZEN / "dataset/graph_cache.py").exists(), "frozen worktree not available")
    def test_existing_modes_identical_to_frozen_code(self):
        from dataset import graph_cache as dev

        spec = importlib.util.spec_from_file_location("frozen_graph_cache", FROZEN / "dataset/graph_cache.py")
        frozen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(frozen)
        nodes = self.record["x"].size(0)
        chain = torch.rand(nodes, 4)
        for mode in ("base", "typed", "typed_context", "typed_chain"):
            for time_feature in ("time_of_day", "relative", "both"):
                for direction in ("forward", "both"):
                    kwargs = {"node_chain": chain} if mode == "typed_chain" else {}
                    a = dev.materialize(self.record, 1, time_feature, mode, direction, **kwargs)
                    b = frozen.materialize(self.record, 1, time_feature, mode, direction, **kwargs)
                    for key in ("x", "edge_index", "edge_attr", "y", "target_mask"):
                        self.assertTrue(torch.equal(getattr(a, key), getattr(b, key)), (mode, time_feature, key))
                    self.assertEqual(dev.model_edge_dim(time_feature, direction),
                                     frozen.model_edge_dim(time_feature, direction))
            self.assertEqual(dev.node_feature_dim(mode), frozen.node_feature_dim(mode))


@unittest.skipIf(torch is None, "PyTorch, PyG, and scikit-learn are not installed")
class Thesis2024TrainingSmokeTests(unittest.TestCase):
    """Two epochs of the 2024 GINE on the address projection through the real trainer (CPU, toy graphs)."""

    def test_train_and_score(self):
        import os

        from models.gnn.gat.hyperparams import GatHyperParams
        from models.gnn.gat.test_gat import TestGAT
        from models.gnn.gat.train_gat import GatTrainer
        from utils.graph import GraphHelper

        logger = logging.getLogger("w4-smoke")
        helper = GraphHelper(logger)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, count in (("train", 16), ("valid", 8), ("test", 8)):
                (root / split).mkdir()
                for i in range(count):
                    anomaly = i % 2 == 0
                    txs = [{"hash": f"{split}{i}-{k}", "time": 1_700_000_000 + 9_000 * k, "fee": 50 if anomaly else 5,
                            "size": 250, "inputs": [{"prev_out": {"addr": f"t{split}{i}", "value": 5_000}},
                                                    {"prev_out": {"addr": f"x{split}{i}-{k}", "value": 900}}],
                            "out": [{"addr": f"o{split}{i}-{k}-{j}", "value": 1_000 * (j + 1)}
                                    for j in range(3 if anomaly else 1)]} for k in range(2)]
                    helper.save_transaction_graph_to_gexf(helper.build_transaction_graph(txs),
                                                          root / split / f"t{split}{i}.gexf",
                                                          "princetonCerber" if anomaly else "white")
            config = json.loads((ROOT / "models/gnn/gine/hyperparams_2024_a_thesis.json").read_text())
            config["dataset"].update({"train": str(root / "train"), "valid": str(root / "valid"),
                                      "test": str(root / "test"), "cache_dir": str(root / "cache"),
                                      "cache_workers": 1, "prune_transactions": None, "extra_white_labels": []})
            config["training"].update({"epochs_number": 2, "num_workers": 0, "checkpoint_dir": str(root / "runs"),
                                       "log_every": 0, "max_nodes_per_batch": None})
            config["testing"]["model_path"] = str(root / "runs" / config["meta"]["version"] / "best.pt")
            path = root / "a.json"
            path.write_text(json.dumps(config))
            hyperparams = GatHyperParams(path)
            previous = os.getcwd()
            os.chdir(root)
            try:
                result = GatTrainer(hyperparams, logger).train_gat()
                state = torch.load(result["best_model_path"], map_location="cpu", weights_only=True)
                tester = TestGAT(hyperparams, logger, directory=str(root / "test"), check_leakage=False)
                _, probs = tester.scores(tester.loader)
            finally:
                os.chdir(previous)
        self.assertIn("conv1.nn.0.weight", state)
        self.assertEqual(tuple(state["conv1.nn.0.weight"].shape), (16, 3))
        self.assertEqual(tuple(probs.shape), (8, 2))


class _Params:
    def __init__(self, **kw):
        self.__dict__.update(kw)


@unittest.skipIf(torch is None, "PyTorch, PyG, and scikit-learn are not installed")
class Gine2024Tests(unittest.TestCase):
    def test_registration_size_and_forward(self):
        from torch_geometric.data import Batch, Data

        from models.gnn.gat.model import build_model

        model = build_model(_Params(architecture="graph_gine_2024", graph_features=False), 12, 8)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1982)
        thesis = build_model(_Params(architecture="graph_gine_2024", graph_features=False), 3, 6)
        self.assertEqual(sum(p.numel() for p in thesis.parameters()), 1719)
        with self.assertRaises(ValueError):
            build_model(_Params(architecture="graph_gine_2024", graph_features="v3"), 12, 8)
        graphs = [Data(x=torch.rand(4, 3), edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]), edge_attr=torch.rand(3, 6))
                  for _ in range(2)]
        out = thesis(Batch.from_data_list(graphs))
        self.assertEqual(tuple(out.shape), (2, 2))
        self.assertTrue(torch.allclose(out.exp().sum(1), torch.ones(2)))

    def test_matches_the_2024_class(self):
        try:
            source = subprocess.run(["git", "-C", str(ROOT), "show", "e0f4a38:models/gnn/gat/model.py"],
                                    capture_output=True, text=True, check=True).stdout
        except (subprocess.CalledProcessError, FileNotFoundError):
            self.skipTest("commit e0f4a38 not available")
        namespace = {}
        exec(compile(source, "e0f4a38_model.py", "exec"), namespace)  # noqa: S102 - our own git history
        from models.gnn.gine.model import GraphGINE2024

        old, new = namespace["GraphGINConv"](12, 8), GraphGINE2024(12, 8)
        self.assertEqual({k: tuple(v.shape) for k, v in old.state_dict().items()},
                         {k: tuple(v.shape) for k, v in new.state_dict().items()})
        new.load_state_dict(old.state_dict())
        old.eval(), new.eval()
        from torch_geometric.data import Batch, Data

        batch = Batch.from_data_list([Data(x=torch.rand(5, 12), edge_index=torch.tensor([[0, 1, 3], [1, 2, 4]]),
                                           edge_attr=torch.rand(3, 8))])
        self.assertTrue(torch.allclose(old(batch), new(batch)))

    def test_optimizer_choice(self):
        from models.gnn.gat.train_gat import build_optimizer

        params = [torch.nn.Parameter(torch.zeros(2))]
        self.assertIsInstance(build_optimizer(_Params(learning_rate=1e-3), params), torch.optim.AdamW)
        adam = build_optimizer(_Params(learning_rate=1e-4, optimizer="adam", weight_decay=5e-4), params)
        self.assertIs(type(adam), torch.optim.Adam)
        self.assertEqual(adam.defaults["weight_decay"], 5e-4)

    def test_configs_build(self):
        from models.gnn.gat.hyperparams import GatHyperParams
        from models.gnn.gat.model import build_model
        from models.gnn.gat.train_gat import input_dims

        expected = {"hyperparams_2024_a_thesis.json": (3, 6, 1719), "hyperparams_2024_b_ours.json": (12, 8, 1982),
                    "hyperparams_place_i_shuffle.json": (12, 8, 182789),
                    "hyperparams_place_ii_v5.json": (7, 8, 186373)}
        for name, (nodes, edges, size) in expected.items():
            hyperparams = GatHyperParams(ROOT / "models/gnn/gine" / name)
            self.assertEqual(input_dims(hyperparams), (nodes, edges), name)
            model = build_model(hyperparams.model, nodes, edges)
            self.assertEqual(sum(p.numel() for p in model.parameters()), size, name)
        a = GatHyperParams(ROOT / "models/gnn/gine/hyperparams_2024_a_thesis.json")
        self.assertEqual((a.training.optimizer, a.training.learning_rate, a.training.weight_decay,
                          a.training.batch_size), ("adam", 1e-4, 5e-4, 32))


class PlacementConfigTests(unittest.TestCase):
    def test_shuffle_is_a_node_table_transform(self):
        from dataset.node_chain import table_spec
        from models.gnn.gat.hyperparams import GatHyperParams

        hyperparams = GatHyperParams(ROOT / "models/gnn/gine/hyperparams_place_i_shuffle.json")
        table, transforms = table_spec(hyperparams.dataset.node_chain_table)
        self.assertIsNone(table)  # tip table node_chain_v1.npy, as v_12_0
        self.assertEqual(transforms, [{"kind": "shuffle_within_graph", "seed": 42}])
        reference = json.loads((ROOT / "models/gnn/gine/hyperparams_v8_nc.json").read_text())
        placement = json.loads((ROOT / "models/gnn/gine/hyperparams_place_i_shuffle.json").read_text())
        for section in ("model", "training"):
            differ = {k for k in reference[section] if reference[section][k] != placement[section].get(k)}
            self.assertEqual(differ, {"checkpoint_dir"} if section == "training" else set(), section)


def _write_features(directory, feature_set, rng, names_by_split):
    from models.tabular.features import feature_columns

    columns = list(feature_columns(feature_set))
    labels = {}
    for split, names in names_by_split.items():
        y = rng.random(len(names)) < 0.3
        x = rng.normal(size=(len(names), len(columns))).astype(np.float32)
        x[:, 0] += 2.0 * y
        x[rng.random(x.shape) < 0.02] = np.nan
        np.savez(Path(directory) / f"{feature_set}_{split}.npz", names=np.array(names), columns=np.array(columns),
                 X=x)
        for name, anomaly in zip(names, y):
            labels[name] = "princetonCerber" if anomaly else "white"
    return labels


@unittest.skipIf(torch is None, "PyTorch, PyG, and scikit-learn are not installed")
class TabularBaselineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        rng = np.random.default_rng(0)
        names = {s: [f"{s}-{i}" for i in range(n)] for s, n in (("train", 400), ("valid", 200), ("test", 200))}
        labels = _write_features(self.root, "v1", rng, names)
        np.savez_compressed(self.root / "graph_meta.npz", graph_id=np.array(list(labels)),
                            raw_label=np.array(list(labels.values())), year=np.full(len(labels), 2020))
        self.labels = labels
        (self.root / "train_names.txt").write_text("\n".join(names["train"][:250]) + "\n")
        self.names = names

    def tearDown(self):
        self.temporary.cleanup()

    def _config(self, estimator, version, **training):
        config = {"meta": {"version": version}, "dataset": {},
                  "training": {"seed": 42, "checkpoint_dir": str(self.root / "runs"), "feature_set": "v1",
                               "estimator": estimator, "features_dir": str(self.root),
                               "graph_meta": str(self.root / "graph_meta.npz"),
                               "monitor": "val_average_precision", **training},
                  "testing": {"threshold_criterion": "f0.5"},
                  "evaluation": {"dominant_families": ["Cerber", "Locky"], "min_family_count": 10}}
        path = self.root / f"{version}.json"
        path.write_text(json.dumps(config))
        from models.gnn.gat.hyperparams import GatHyperParams

        return GatHyperParams(path)

    def test_estimators_from_exported_matrices(self):
        from unittest import mock

        from models.tabular.train_tabular import train_tabular

        with mock.patch("models.gnn.gat.train_gat.graph_cache", side_effect=AssertionError("cache opened")):
            for estimator, grid in (("logreg", [{"C": 0.1}, {"C": 1.0}]),
                                    ("rf", [{"max_depth": 6, "min_samples_leaf": 5}]),
                                    ("hgb", [{"learning_rate": 0.1, "max_leaf_nodes": 15}])):
                hyperparams = self._config(estimator, f"v_{estimator}", estimator_grid=grid, n_jobs=1)
                result, model, rows, datasets = train_tabular(hyperparams, logging.getLogger("w4-tab"))
                self.assertIsNone(rows)
                self.assertGreater(result["test_roc_auc"], 0.8, estimator)
                self.assertEqual(len(result["trials"]), len(grid))
                run = self.root / "runs" / f"v_{estimator}"
                for split in ("valid", "test"):
                    stored = np.load(run / f"scores_{split}.npz")
                    self.assertEqual(stored["names"].tolist(), self.names[split])
                    self.assertEqual(len(stored["scores"]), len(self.names[split]))
                self.assertEqual(result["estimator"], estimator)

    def test_restrict_training_by_name(self):
        from models.tabular.train_tabular import train_tabular

        hyperparams = self._config("logreg", "v_restricted", estimator_grid=[{"C": 1.0}],
                                   train_names=str(self.root / "train_names.txt"))
        result, *_ = train_tabular(hyperparams, logging.getLogger("w4-tab"))
        self.assertEqual(result["training_graphs"], 250)
        self.assertEqual(result["restricted"], {"train": 250})
        self.assertEqual(result["validation_graphs"], 200)

    def test_column_subset(self):
        from models.tabular.train_tabular import train_tabular

        hyperparams = self._config("rf", "v_subset", estimator_grid=[{"max_depth": 4, "min_samples_leaf": 5}],
                                   feature_columns=["tgt_received", "tgt_recv_deg"], n_jobs=1)
        result, model, *_ = train_tabular(hyperparams, logging.getLogger("w4-tab"))
        self.assertEqual(model.columns, ["tgt_received", "tgt_recv_deg"])
        self.assertEqual(result["feature_columns"], ["tgt_received", "tgt_recv_deg"])

    def test_export_raw_labels_preferred_and_csv_meta(self):
        from models.tabular.train_tabular import load_exported, read_raw_labels

        meta = read_raw_labels(self.root / "graph_meta.npz")
        self.assertEqual(meta, self.labels)
        with gzip.open(self.root / "meta.csv.gz", "wt", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["graph_id", "raw_label"])
            writer.writerows(self.labels.items())
        self.assertEqual(read_raw_labels(self.root / "meta.csv.gz"), self.labels)
        path = self.root / "v1_test.npz"
        table = dict(np.load(path))
        flipped = ["white" if self.labels[n] != "white" else "princetonLocky" for n in table["names"].tolist()]
        np.savez(path, **table, raw_labels=np.array(flipped))  # the export's labels win over graph_meta
        names, raw, matrix, _ = load_exported(self.root, "v1", "test", meta)
        self.assertEqual(raw, flipped)
        self.assertEqual(matrix.dtype, np.float64)
        np.savez(path, **table, raw_labels=np.array([], dtype=str))  # empty labels -> graph_meta
        self.assertEqual(load_exported(self.root, "v1", "test", meta)[1], [self.labels[n] for n in names])

    def test_unknown_estimator(self):
        from models.tabular.train_tabular import train_tabular

        with self.assertRaises(ValueError):
            train_tabular(self._config("svm", "v_svm"), logging.getLogger("w4-tab"))


@unittest.skipIf(torch is None, "PyTorch, PyG, and scikit-learn are not installed")
@unittest.skipUnless((FROZEN / "models/tabular/train_tabular.py").exists(), "frozen worktree not available")
class TabularCacheModeIdentityTests(unittest.TestCase):
    """Gradient boosting from the graph cache (every run before plan v1.1) trains exactly as the frozen code."""

    def test_same_result_as_frozen_code(self):
        from utils.graph import GraphHelper

        spec = importlib.util.spec_from_file_location("frozen_train_tabular", FROZEN / "models/tabular/train_tabular.py")
        frozen = importlib.util.module_from_spec(spec)
        sys.modules["frozen_train_tabular"] = frozen  # model.pkl pickles the frozen TabularModel class
        self.addCleanup(sys.modules.pop, "frozen_train_tabular", None)
        spec.loader.exec_module(frozen)
        from models.gnn.gat.hyperparams import GatHyperParams
        from models.tabular import train_tabular as dev

        helper = GraphHelper(logging.getLogger("w4-test"))
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, count in (("train", 60), ("valid", 30), ("test", 30)):
                (root / split).mkdir()
                for i in range(count):
                    anomaly = i % 3 == 0
                    fanout = int(rng.integers(1, 6)) + (4 if anomaly else 0)
                    txs = [{"hash": f"{split}-{i}-{k}", "time": 1_600_000_000 + 5000 * k + 77 * i, "fee": 100 + k,
                            "size": 200, "inputs": [{"prev_out": {"addr": f"t{split}{i}", "value": 9_000 + i}}],
                            "out": [{"addr": f"o{split}{i}-{k}-{j}", "value": 100 * (j + 1)} for j in range(fanout)]}
                           for k in range(int(rng.integers(1, 4)))]
                    txs += [{"hash": f"{split}-{i}-r{k}", "time": 1_500_000_000 + int(rng.integers(0, 10**8)),
                             "fee": int(rng.integers(10, 900)), "size": int(rng.integers(150, 900)),
                             "inputs": [{"prev_out": {"addr": f"p{split}{i}-{k}-{j}",
                                                      "value": int(rng.integers(1_000, 90_000))}}
                                        for j in range(int(rng.integers(1, 4)))],
                             "out": [{"addr": f"t{split}{i}", "value": int(rng.integers(500, 50_000))},
                                     {"addr": f"c{split}{i}-{k}", "value": int(rng.integers(100, 9_000))}]}
                            for k in range(int(rng.integers(1, 5)))]
                    helper.save_transaction_graph_to_gexf(helper.build_transaction_graph(txs),
                                                          root / split / f"t{split}{i}.gexf",
                                                          "princetonCerber" if anomaly else "white")
            results = {}
            for name, module in (("frozen", frozen), ("dev", dev)):
                config = {"meta": {"version": f"v_{name}"},
                          "dataset": {"train": str(root / "train"), "valid": str(root / "valid"),
                                      "test": str(root / "test"), "cache_dir": str(root / "cache"),
                                      "cache_workers": 1},
                          "training": {"seed": 42, "checkpoint_dir": str(root / "runs"), "feature_set": "v1",
                                       "monitor": "val_average_precision"},
                          "testing": {"threshold_criterion": "f0.5"},
                          "evaluation": {"dominant_families": ["Cerber", "Locky"], "min_family_count": 10}}
                path = root / f"{name}.json"
                path.write_text(json.dumps(config))
                result, model, rows, datasets = module.train_tabular(GatHyperParams(path), logging.getLogger("w4"))
                result.pop("finished")
                for trial in result["trials"]:
                    trial.pop("seconds")
                result.pop("version")
                results[name] = (result, model.scores(rows["test"]))
        self.assertEqual(results["frozen"][0], results["dev"][0])
        self.assertTrue(np.array_equal(results["frozen"][1], results["dev"][1]))


class Table16ScriptTests(unittest.TestCase):
    def test_breakdown_with_graph_meta(self):
        spec = importlib.util.spec_from_file_location("white_kind_breakdown",
                                                      ROOT / "data/models/audit/white_kind_breakdown.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ["a1", "a2", "w1", "w2", "w3", "w4"]
            labels = ["princetonCerber", "scam_x", "white", "white", "white", "white"]
            scores = [0.9, 0.2, 0.8, 0.1, 0.7, 0.05]
            ens = root / "ens"
            ens.mkdir()
            np.savez(ens / "scores_test.npz", names=np.array(names), scores=np.array(scores))
            (ens / "result.json").write_text(json.dumps({"threshold": 0.5}))
            rows = [("a1", labels[0], "", "", 2016), ("a2", labels[1], "", "", 2021),
                    ("w1", "white", "block_sampled", "scan_topup2/white_2020_v2", 2020),
                    ("w2", "white", "block_sampled", "scan", 2015),
                    ("w3", "white", "exchange_customer", "", 2022), ("w4", "white", "lightning", "", 2023)]
            columns = list(zip(*rows))
            np.savez_compressed(root / "graph_meta.npz", graph_id=np.array(columns[0]), raw_label=np.array(columns[1]),
                                white_kind=np.array(columns[2]), white_batch=np.array(columns[3]),
                                year=np.array(columns[4], dtype=np.int64))
            out = module.run(ens, graph_meta=root / "graph_meta.npz")
        rows = {r["row"]: r for r in out["table16"]}
        self.assertEqual((rows["Random sample from the chain"]["graphs"],
                          rows["Random sample from the chain"]["false_alarms"]), (2, 1))
        self.assertEqual(rows["Exchange customers"]["false_alarms"], 1)
        self.assertEqual(out["false_alarms"], 2)
        self.assertEqual(out["flagged_anomalies"], 1)
        self.assertEqual(out["block_sampled_by_year"]["2020"]["false_alarms"], 1)
        self.assertEqual(set(out["block_sampled_by_batch"]), {"scan_topup2/white_2020_v2", "scan"})


if __name__ == "__main__":
    unittest.main()

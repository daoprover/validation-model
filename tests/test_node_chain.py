import importlib.util
import logging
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

_V8 = Path(__file__).parent.parent / "data/models/v8"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _V8 / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _transactions(prefix, count, fanout):
    transactions = []
    for index in range(count):
        transactions.append({
            "hash": f"{prefix}-tx-{index}", "time": 1_700_000_000 + index * 7_000, "fee": 100 + index, "size": 250,
            "inputs": [{"prev_out": {"addr": prefix, "value": 5_000 + index}},
                       {"prev_out": {"addr": f"{prefix}-in-{index}", "value": 700}}],
            "out": [{"addr": f"{prefix}-out-{index}-{k}", "value": 1_000 + k} for k in range(fanout)],
        })
    return transactions


@unittest.skipIf(torch is None, "PyTorch, PyG, and scikit-learn are not installed")
class NodeChainTests(unittest.TestCase):
    def setUp(self):
        from sklearn.preprocessing import LabelEncoder
        from utils.graph import GraphHelper

        self.index = _load("node_chain_index")
        self.build = _load("build_node_chain_features")
        self.logger = logging.getLogger("node-chain-test")
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.graphs = self.root / "split" / "train"
        self.graphs.mkdir(parents=True)
        helper = GraphHelper(self.logger)
        for name, label, count, fanout in (("small", "princetonCerber", 4, 3), ("wide", "white", 3, 40)):
            helper.save_transaction_graph_to_gexf(
                helper.build_transaction_graph(_transactions(name, count, fanout)), self.graphs / f"{name}.gexf", label)
        self.encoder = LabelEncoder().fit(["anomaly", "white"])

    def tearDown(self):
        self.temporary.cleanup()

    def _named(self, dataset, cache, stem, exclude=None):
        key = next(k for k in dataset.keys if k[0] == stem)
        record = cache.load(key)
        named = self.index.name_nodes(str(self.graphs / f"{stem}.gexf"), stem, cache.max_tx_fanout, cache.seed, exclude)
        return record, named

    def test_named_nodes_match_cached_records(self):
        from dataset.graph_cache import CachedGraphDataset, GraphCache, transaction_key

        cache = GraphCache(self.root / "cache", max_tx_fanout=10, seed=7)
        dataset = CachedGraphDataset(str(self.graphs), self.encoder, cache, workers=1)
        for stem in ("small", "wide"):  # "wide" is fanout-sampled: 42 address neighbours per transaction
            record, (kind, hashes, target, source, destination) = self._named(dataset, cache, stem)
            self.assertTrue(np.array_equal(kind == self.index.TRANSACTION, record["node_type"].numpy() == 1))
            self.assertEqual(target, int(record["target"]))
            self.assertEqual(int(kind[target]), self.index.LABELED)
            self.assertTrue(np.array_equal(np.stack([source, destination]), record["edge_index"].numpy()))
            self.assertEqual(int((kind == self.index.LABELED).sum()), 1)
        meta = dataset.meta[[k[0] for k in dataset.keys].index("wide")]
        self.assertLess(meta["num_nodes"], meta["full_nodes"])
        # Hashes follow the schemes of the chain tables and of the leakage checks.
        record, (kind, hashes, target, _, _) = self._named(dataset, cache, "small")
        expected = {self.index._hash(f"small-in-{i}".encode()) for i in range(4)}
        self.assertTrue(expected <= set(hashes[kind == self.index.ADDRESS].tolist()))
        self.assertEqual(sorted(hashes[kind == self.index.TRANSACTION].tolist()),
                         sorted(transaction_key(f"transaction:small-tx-{i}") for i in range(4)))

    def test_pruned_records_are_named_too(self):
        from dataset.graph_cache import CachedGraphDataset, GraphCache, transaction_key

        cache = GraphCache(self.root / "cache", max_tx_fanout=10, seed=7)
        removed = np.array([transaction_key("transaction:wide-tx-1")], dtype=np.uint64)
        dataset = CachedGraphDataset(str(self.graphs), self.encoder, cache, workers=1, prune={"wide": removed})
        record, (kind, hashes, target, source, destination) = self._named(dataset, cache, "wide", removed)
        self.assertEqual(len(kind), record["x"].size(0))
        self.assertTrue(np.array_equal(kind == self.index.TRANSACTION, record["node_type"].numpy() == 1))
        self.assertEqual(target, int(record["target"]))
        self.assertTrue(np.array_equal(np.stack([source, destination]), record["edge_index"].numpy()))
        self.assertNotIn(int(removed[0]), hashes[kind == self.index.TRANSACTION].tolist())

    def test_features_table_and_typed_chain_input(self):
        from dataset.graph_cache import CachedGraphDataset, GraphCache, node_feature_dim
        from dataset.node_chain import NODE_CHAIN_COLUMNS, NODE_CHAIN_INDEX, NODE_CHAIN_TABLE, NodeChainStore

        # Chain tables of three addresses: row 0 is busy and old, row 2 never spent.
        tx = np.array([1000, 4, 1], dtype=np.uint32)
        recv = np.array([400, 2, 1], dtype=np.uint32)
        first = np.array([100, 500, 900], dtype=np.uint32)
        last = np.array([1099, 500, 900], dtype=np.uint32)
        values = self.build.node_features(np.array([0, -1, 2, 1]), tx, recv, first, last)
        self.assertEqual(values.shape, (4, len(NODE_CHAIN_COLUMNS)))
        np.testing.assert_allclose(values[0], [np.log1p(1000), 0.0, np.log(1000), 0.4], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(values[1], 0.0)
        np.testing.assert_allclose(values[2], [np.log1p(1), 0.0, 0.0, 1.0], rtol=1e-6)
        np.testing.assert_allclose(values[3], [np.log1p(4), np.log(4), 0.0, 0.5], rtol=1e-6)

        cache = GraphCache(self.root / "cache", max_tx_fanout=10, seed=7)
        plain = CachedGraphDataset(str(self.graphs), self.encoder, cache, node_features="typed", workers=1)
        with self.assertRaises(FileNotFoundError):
            CachedGraphDataset(str(self.graphs), self.encoder, cache, node_features="typed_chain", workers=1)
        # A table with a recognisable value per node: column 0 holds the node's position in its graph.
        directory = self.root / "split" / "chain_features"
        directory.mkdir()
        stems, offsets, rows = [], [0], []
        for key, nodes in reversed(list(zip(plain.keys, plain.num_nodes))):  # stored in another order
            stems.append(key[0])
            offsets.append(offsets[-1] + nodes)
            block = np.zeros((nodes, len(NODE_CHAIN_COLUMNS)), dtype=np.float16)
            block[:, 0] = np.arange(nodes) % 50 + 1
            rows.append(block)
        np.save(directory / NODE_CHAIN_TABLE, np.concatenate(rows))
        np.savez(directory / NODE_CHAIN_INDEX, stems=np.array(stems), offsets=np.array(offsets, dtype=np.int64))
        dataset = CachedGraphDataset(str(self.graphs), self.encoder, cache, node_features="typed_chain", workers=1)
        self.assertEqual(node_feature_dim("typed_chain"), node_feature_dim("typed") + len(NODE_CHAIN_COLUMNS) + 1)
        for idx in range(len(dataset)):
            data, reference = dataset[idx], plain[idx]
            width = node_feature_dim("typed")
            self.assertEqual(data.x.size(1), node_feature_dim("typed_chain"))
            self.assertTrue(torch.equal(data.x[:, :width], reference.x))
            is_transaction, is_labeled = reference.x[:, -2] == 1, reference.x[:, -1] == 1
            known = data.x[:, -1] == 1
            self.assertTrue(torch.equal(known, ~is_transaction & ~is_labeled))
            self.assertEqual(float(data.x[~known, width:].abs().sum()), 0.0)  # no statistics for them
            expected = torch.arange(data.x.size(0)) % 50 + 1.0
            self.assertTrue(torch.equal(data.x[known, width], expected[known]))
        # Stores survive pickling (DataLoader workers) and refuse graphs missing from the table.
        import pickle
        store = pickle.loads(pickle.dumps(dataset.node_chain))
        self.assertEqual(tuple(store.rows(0).shape), (dataset.num_nodes[0], len(NODE_CHAIN_COLUMNS)))
        with self.assertRaises(KeyError):
            NodeChainStore(str(self.graphs), ["small", "absent"])

        # Another table of the same layout (dataset.node_chain_table): statistics as of the graph's time.
        from dataset.node_chain import node_chain_index_name
        from models.gnn.gat.hyperparams import DatasetParams

        self.assertEqual(node_chain_index_name(NODE_CHAIN_TABLE), NODE_CHAIN_INDEX)
        np.save(directory / "node_chain_other.npy", np.concatenate(rows) * 2)
        np.savez(directory / node_chain_index_name("node_chain_other.npy"), stems=np.array(stems),
                 offsets=np.array(offsets, dtype=np.int64))
        other = CachedGraphDataset(str(self.graphs), self.encoder, cache, node_features="typed_chain", workers=1,
                                   node_chain_table="node_chain_other.npy")
        known = dataset[0].x[:, -1] == 1
        self.assertTrue(torch.equal(other[0].x[known, width], dataset[0].x[known, width] * 2))
        self.assertEqual(DatasetParams({"node_chain_table": "node_chain_other.npy"}).node_chain_table,
                         "node_chain_other.npy")
        self.assertIsNone(DatasetParams({}).node_chain_table)

        # As-of statistics: an address seen from block 100 to 1099 with 1000 transactions, graph at block 599.
        import importlib.util
        spec = importlib.util.spec_from_file_location("build_node_chain_asof", "data/models/v8/build_node_chain_asof.py")
        asof_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(asof_module)
        asof = asof_module.asof_features(np.array([0, 0, 0, -1, 1]), np.array([599.0, 5000.0, np.nan, 599.0, 400.0]),
                                         tx, recv, first, last)
        np.testing.assert_allclose(asof[0], [np.log1p(500), 0.0, np.log(500), 0.4], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(asof[1], values[0], rtol=1e-6, atol=1e-6)   # after its last block: tip values
        np.testing.assert_allclose(asof[2], values[0], rtol=1e-6, atol=1e-6)   # unknown graph time: tip values
        np.testing.assert_allclose(asof[3], 0.0)
        np.testing.assert_allclose(asof[4], [np.log1p(1), 0.0, 0.0, 0.5], rtol=1e-6, atol=1e-6)  # before its first block

    def test_training_and_testing_run_with_node_chain_inputs(self):
        import os
        from types import SimpleNamespace

        from dataset.graph_cache import GraphCache
        from dataset.node_chain import NODE_CHAIN_INDEX, NODE_CHAIN_TABLE
        from models.gnn.gat.test_gat import TestGAT
        from models.gnn.gat.train_gat import GatTrainer
        from utils.graph import GraphHelper

        # A split with a real table: nodes named by the pass, statistics from made-up chain tables.
        helper = GraphHelper(self.logger)
        for part, count in (("train", 8), ("valid", 4), ("test", 4)):
            directory = self.root / "split" / part
            directory.mkdir(exist_ok=True)
            for path in directory.glob("*.gexf"):
                path.unlink()
            for index in range(count):
                anomaly = index % 2 == 0
                transactions = _transactions(f"{part}{index}", 2 + anomaly, 3 if anomaly else 12)
                helper.save_transaction_graph_to_gexf(helper.build_transaction_graph(transactions),
                                                      directory / f"{part}{index}.gexf", "ransomware" if anomaly else "white")
        named = {}
        for path in sorted((self.root / "split").glob("*/*.gexf")):
            named[path.stem] = self.index.name_nodes(str(path), path.stem, 10, 42)[:2]
        addresses = np.unique(np.concatenate([h[k == self.index.ADDRESS] for k, h in named.values()]))
        rng = np.random.default_rng(0)
        tx = rng.integers(1, 5000, len(addresses)).astype(np.uint32)
        recv = (tx * rng.random(len(addresses))).astype(np.uint32)
        first = rng.integers(0, 1000, len(addresses)).astype(np.uint32)
        last = first + rng.integers(0, 5000, len(addresses)).astype(np.uint32)
        stems, offsets, blocks = [], [0], []
        for stem, (kind, hashes) in named.items():
            index = np.where(kind == self.index.ADDRESS, np.searchsorted(addresses, hashes), -1)
            blocks.append(self.build.node_features(index, tx, recv, first, last).astype(np.float16))
            stems.append(stem)
            offsets.append(offsets[-1] + len(kind))
        directory = self.root / "split" / "chain_features"
        directory.mkdir()
        np.save(directory / NODE_CHAIN_TABLE, np.concatenate(blocks))
        np.savez(directory / NODE_CHAIN_INDEX, stems=np.array(stems), offsets=np.array(offsets, dtype=np.int64))

        split = self.root / "split"
        previous = os.getcwd()
        os.chdir(self.root)
        try:
            for architecture, extra in (("graph_gine", {"edge_features_to_nodes": False}),
                                        ("graph_sage_autoencoder", {"edge_features_to_nodes": True, "encoded_channels": 8,
                                                                    "reconstruction_weight": 0.1})):
                hyperparams = SimpleNamespace(
                    meta=SimpleNamespace(version="nc"),
                    dataset=SimpleNamespace(train=str(split / "train"), valid=str(split / "valid"), test=str(split / "test"),
                                            dataset_fraction=1.0, cache_dir=str(self.root / "cache_nc"), max_tx_fanout=10,
                                            node_features="typed_chain", edge_direction="both"),
                    model=SimpleNamespace(architecture=architecture, hidden_channels=16, num_layers=2, dropout=0.1,
                                          pooling=["mean", "max", "target"], aggr="mean", graph_features="v3", **extra),
                    training=SimpleNamespace(seed=42, validation_split=0.25, batch_size=4, learning_rate=1e-3, clipnorm=1.0,
                                             epochs_number=2, class_weighted_loss=True,
                                             checkpoint_dir=f"runs_{architecture}", log_every=0),
                    testing=SimpleNamespace(batch_size=4, show_plots=False),
                )
                result = GatTrainer(hyperparams, self.logger).train_gat()
                self.assertEqual(result["training_size"], 8)
                self.assertTrue(np.isfinite(result["history"][-1]["training_loss"]))
                hyperparams.testing.model_path = str(self.root / result["best_model_path"])
                metrics = TestGAT(hyperparams, self.logger).test()
                self.assertTrue(np.isfinite(metrics["average_precision"]))
        finally:
            os.chdir(previous)
        # The cached records of this split are the ones the table was named for.
        cache = GraphCache(self.root / "cache_nc", max_tx_fanout=10, seed=42)
        self.assertEqual(len(cache.index), 16)


if __name__ == "__main__":
    unittest.main()

import logging
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    __import__("torch_geometric")
    __import__("sklearn")
except ImportError:
    torch = None


def _transactions(prefix, count, fanout=2, start=1_700_000_000):
    transactions = []
    for index in range(count):
        transactions.append({
            "hash": f"{prefix}-tx-{index}",
            "time": start + index * 7_000 if index != 1 else 0,  # one transaction without a time
            "fee": 100 + index,
            "size": 250 + index,
            "inputs": [{"prev_out": {"addr": "target", "value": 5_000 + index}},
                       {"prev_out": {"addr": f"{prefix}-in-{index}", "value": 700}}],
            "out": [{"addr": f"{prefix}-out-{index}-{k}", "value": 1_000 + k} for k in range(fanout)],
        })
    return transactions


@unittest.skipIf(torch is None, "PyTorch, PyG, and scikit-learn are not installed")
class GraphCacheTests(unittest.TestCase):
    def setUp(self):
        from sklearn.preprocessing import LabelEncoder
        from utils.graph import GraphHelper

        self.logger = logging.getLogger("graph-cache-test")
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.graphs = self.root / "graphs"
        self.graphs.mkdir()
        helper = GraphHelper(self.logger)
        for name, label, count, fanout in (("target", "princetonCerber", 4, 3), ("other", "white", 3, 40)):
            transactions = _transactions(name, count, fanout)
            if name == "other":
                for tx in transactions:
                    tx["inputs"][0]["prev_out"]["addr"] = "other"
            helper.save_transaction_graph_to_gexf(
                helper.build_transaction_graph(transactions), self.graphs / f"{name}.gexf", label)
        self.encoder = LabelEncoder().fit(["anomaly", "white"])

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def _edges(data):
        rows = []
        for (source, target), attrs in zip(data.edge_index.t().tolist(), data.edge_attr.tolist()):
            rows.append((tuple(data.x[source].tolist()), tuple(data.x[target].tolist()),
                         tuple(round(v, 5) for v in attrs)))
        return sorted(rows)

    def test_records_match_the_networkx_loader(self):
        from dataset.data_loader import GraphDatasetLoader
        from dataset.graph_cache import CachedGraphDataset, GraphCache

        for time_feature in ("time_of_day", "relative", "both"):
            reference = GraphDatasetLoader(str(self.graphs), self.encoder, self.logger, edge_time_feature=time_feature)
            cached = CachedGraphDataset(str(self.graphs), self.encoder, GraphCache(self.root / "cache"),
                                        time_feature=time_feature, workers=1)
            self.assertEqual(len(reference), len(cached))
            for index in range(len(cached)):
                expected, actual = reference[index], cached[index]
                self.assertTrue(torch.equal(expected.x, actual.x), time_feature)
                self.assertEqual(expected.y.tolist(), actual.y.tolist())
                self.assertEqual(self._edges(expected), self._edges(actual), time_feature)
                self.assertEqual(int(actual.target_mask.sum()), 1)

    def test_options_fanout_and_reuse(self):
        from dataset.graph_cache import CachedGraphDataset, GraphCache, model_edge_dim, node_feature_dim

        cache = GraphCache(self.root / "cache", max_tx_fanout=10)
        dataset = CachedGraphDataset(str(self.graphs), self.encoder, cache, node_features="typed",
                                     edge_direction="both", workers=1)
        other = dataset.keys.index(next(k for k in dataset.keys if k[0] == "other"))
        meta = dataset.meta[other]
        self.assertEqual(meta["sampled_transactions"], 3)
        self.assertLess(meta["num_nodes"], meta["full_nodes"])
        data = dataset[other]
        self.assertEqual(data.x.size(1), node_feature_dim("typed"))
        self.assertEqual(data.edge_attr.size(1), model_edge_dim("time_of_day", "both"))
        self.assertEqual(data.edge_index.size(1), 2 * meta["num_edges"])
        # The labeled address survives sampling and is flagged in the last column.
        self.assertEqual(int(data.x[:, -1].sum()), 1)
        self.assertEqual(data.x[data.target_mask, -1].item(), 1.0)
        # Each transaction keeps <= 10 address neighbours (2 inputs, sampled outputs).
        transactions = (data.x[:, -2] == 1).nonzero().flatten().tolist()
        forward = data.edge_index[:, data.edge_attr[:, -1] == 0]
        for tx in transactions:
            neighbours = set(forward[0][forward[1] == tx].tolist()) | set(forward[1][forward[0] == tx].tolist())
            self.assertLessEqual(len(neighbours), 10)
        # Deterministic: a second cache on another root builds identical records.
        again = CachedGraphDataset(str(self.graphs), self.encoder, GraphCache(self.root / "cache2", max_tx_fanout=10),
                                   node_features="typed", edge_direction="both", workers=1)
        self.assertTrue(torch.equal(again[other].edge_index, data.edge_index))
        # Reuse: an existing index means nothing is rebuilt.
        record_path = cache.path(dataset.keys[0])
        mtime = record_path.stat().st_mtime_ns
        CachedGraphDataset(str(self.graphs), self.encoder, GraphCache(self.root / "cache", max_tx_fanout=10), workers=1)
        self.assertEqual(record_path.stat().st_mtime_ns, mtime)

    def test_pruned_records_drop_listed_transactions(self):
        import numpy as np

        from dataset.graph_cache import (CachedGraphDataset, GraphCache, build_record, prune_digest,
                                         transaction_key)
        from utils.graph import GraphHelper

        cache = GraphCache(self.root / "cache", max_tx_fanout=10, seed=1, logger=self.logger)
        plain = CachedGraphDataset(str(self.graphs), self.encoder, cache, logger=self.logger, workers=1)
        position = [key[0] for key in plain.keys].index("target")
        base_meta = plain.meta[position]
        removed = [transaction_key("transaction:target-tx-0"), transaction_key("transaction:target-tx-2")]
        prune = {"target": np.array(removed, dtype=np.uint64)}
        dataset = CachedGraphDataset(str(self.graphs), self.encoder, cache, logger=self.logger, workers=1,
                                     prune=prune)
        keys = {key[0]: key for key in dataset.keys}
        self.assertEqual(keys["target"][3], prune_digest(removed))
        self.assertEqual(len(keys["other"]), 3)  # graphs without a prune entry keep their record
        meta = dataset.meta[dataset.keys.index(keys["target"])]
        self.assertEqual(set(meta["transactions"].tolist()), set(base_meta["transactions"].tolist()) - set(removed))
        self.assertEqual(meta["pruned_transactions"], 2)

        # Same structure as a graph built without the two transactions (address features aside).
        helper = GraphHelper(self.logger)
        kept = [tx for index, tx in enumerate(_transactions("target", 4, 3)) if index not in (0, 2)]
        reference_path = self.root / "reference.gexf"
        helper.save_transaction_graph_to_gexf(helper.build_transaction_graph(kept), str(reference_path),
                                              "princetonCerber")
        reference, reference_meta = build_record(str(reference_path), "target", 10, 1)
        record = cache.load(keys["target"])
        self.assertEqual(meta["num_nodes"], reference_meta["num_nodes"])
        self.assertEqual(meta["num_edges"], reference_meta["num_edges"])
        self.assertTrue(torch.equal(record["node_type"].sort().values, reference["node_type"].sort().values))
        self.assertEqual(int(record["node_type"][record["target"]]), 0)
        self.assertTrue(torch.equal(record["x"][record["node_type"] == 1].sort(dim=0).values,
                                    reference["x"][reference["node_type"] == 1].sort(dim=0).values))
        self.assertEqual(sorted(record["timestamp"].tolist()), sorted(reference["timestamp"].tolist()))
        data = dataset[dataset.keys.index(keys["target"])]
        self.assertEqual(data.x.shape[0], meta["num_nodes"])
        # Reuse: a second dataset finds the pruned record.
        again = CachedGraphDataset(str(self.graphs), self.encoder, cache, logger=self.logger, workers=1, prune=prune)
        self.assertEqual(again.keys, dataset.keys)

    def test_node_budget_batches(self):
        from dataset.graph_cache import NodeBudgetBatchSampler

        sizes = [5, 50, 5, 5, 200, 5]
        sampler = NodeBudgetBatchSampler(sizes, batch_size=3, max_nodes=60, shuffle=True, seed=1)
        batches = list(sampler)
        self.assertEqual(sorted(i for batch in batches for i in batch), list(range(len(sizes))))
        for batch in batches:
            self.assertLessEqual(len(batch), 3)
            self.assertTrue(len(batch) == 1 or sum(sizes[i] for i in batch) <= 60)
        self.assertEqual(batches, list(sampler))
        sampler.set_epoch(1)
        self.assertEqual(len(sampler), len(list(sampler)))


@unittest.skipIf(torch is None, "PyTorch is not installed")
class CallbackTests(unittest.TestCase):
    def test_best_checkpoint_saves_only_improvements(self):
        import json

        from models.gnn.gat.callbacks import BestModelCheckpoint, EarlyStopping

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            model = torch.nn.Linear(2, 2)
            hook = BestModelCheckpoint(path, monitor="val_average_precision", mode="max")
            stopper = EarlyStopping(patience=2, monitor="val_average_precision", mode="max")
            saved, stops = [], []
            for epoch, value in enumerate([0.5, 0.7, float("nan"), 0.6, 0.65]):
                with torch.no_grad():
                    model.weight.fill_(epoch)
                saved.append(hook(epoch, {"val_average_precision": value}, model))
                stops.append(stopper({"val_average_precision": value}))
            self.assertEqual(saved, [True, True, False, False, False])
            self.assertEqual(stops, [False, False, False, True, True])
            self.assertTrue(torch.all(torch.load(path, weights_only=True)["weight"] == 1))
            self.assertEqual(json.loads(path.with_suffix(".json").read_text())["epoch"], 1)


if __name__ == "__main__":
    unittest.main()

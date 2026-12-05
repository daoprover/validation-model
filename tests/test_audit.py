import logging
import pickle
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    __import__("torch_geometric")
    __import__("sklearn")
except ImportError:
    torch = None


def _tx(name, spender, receivers):
    return {"hash": name, "time": 1_600_000_000, "fee": 1, "size": 100,
            "inputs": [{"prev_out": {"addr": spender, "value": 100}}],
            "out": [{"addr": receiver, "value": 10} for receiver in receivers]}


@unittest.skipIf(torch is None, "PyTorch, PyG, and scikit-learn are not installed")
class AuditTests(unittest.TestCase):
    def test_audit_finds_shared_transactions_and_accepts_the_prune_map(self):
        import numpy as np
        from sklearn.preprocessing import LabelEncoder

        from dataset.graph_cache import CachedGraphDataset, GraphCache, transaction_key
        from evaluation.audit import audit_split
        from utils.graph import GraphHelper

        logger = logging.getLogger("audit-test")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            helper = GraphHelper(logger)
            graphs = {
                "train": {"t1": ([_tx("a", "t1", ["x1"]), _tx("shared", "t1", ["v1"])], "princetonLocky"),
                          "t2": ([_tx("b", "t2", ["x2"])], "white")},
                "valid": {"v1": ([_tx("shared", "t1", ["v1"]), _tx("c", "v1", ["x1"])], "princetonLocky")},
                "test": {"s1": ([_tx("d", "s1", ["y"])], "white"),
                         "s2": ([_tx("e", "s2", ["z"])], "princetonCerber")},
            }
            for split, items in graphs.items():
                (root / split).mkdir()
                for name, (txs, label) in items.items():
                    helper.save_transaction_graph_to_gexf(helper.build_transaction_graph(txs),
                                                          str(root / split / f"{name}.gexf"), label)
            cache = GraphCache(root / "cache", logger=logger)
            encoder = LabelEncoder().fit(["anomaly", "white"])
            for split in graphs:
                CachedGraphDataset(str(root / split), encoder, cache, logger=logger, workers=1)
            directories = {split: str(root / split) for split in graphs}

            report = audit_split(directories, cache.dir, workers=1)
            self.assertFalse(report["safe"])
            self.assertEqual(report["checks"]["shared_transactions"]["count"], 1)
            self.assertEqual(report["checks"]["duplicate_addresses"]["count"], 0)
            # v1 (valid target) is an address node of the train graph t1.
            self.assertEqual(report["checks"]["target_exposure"]["valid"]["in_train_graphs"], 1)
            self.assertEqual(report["checks"]["target_exposure"]["test"]["in_train_graphs"], 0)
            # v1's other addresses: t1 and x1, both seen in train.
            self.assertEqual(report["checks"]["counterparty_overlap"]["valid"]["median_seen_share"], 1.0)
            self.assertEqual(report["splits"]["test"]["families_unseen_in_train"], {"Cerber": 1})

            prune_path = root / "prune.pkl"
            prune_path.write_bytes(pickle.dumps({"t1": np.array([transaction_key("transaction:shared")],
                                                                dtype=np.uint64)}))
            report = audit_split(directories, cache.dir, prune_path, workers=1, scan_addresses=False)
            self.assertTrue(report["safe"])
            self.assertEqual(report["checks"]["pruned_training_graphs"], 1)


if __name__ == "__main__":
    unittest.main()

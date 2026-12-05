import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from models.tabular.features import (CHAIN_ACTIVITY, CHAIN_ASOF, CHAIN_DEGREE, VISIBLE_V3, chain_feature_tensor,
                                     chain_rows, chain_table_path, feature_columns, feature_table, to_matrix)


def _write_table(root, file_name, addresses, names, values):
    directory = Path(root) / "chain_features"
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / file_name, addresses=np.array(addresses), names=np.array(names),
             values=np.array(values, dtype=np.float32))


class ChainFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "split"
        (self.root / "train").mkdir(parents=True)
        self.addresses = ["addrB", "addrA", "addrC"]
        # Columns are stored in another order than the model's, to check they are matched by name.
        self.names = list(reversed(CHAIN_DEGREE))
        self.values = np.arange(len(self.addresses) * len(self.names), dtype=float).reshape(len(self.addresses), -1)
        self.values[2, 0] = np.nan
        _write_table(self.root, "chain_degree_v1.npz", self.addresses, self.names, self.values)

    def tearDown(self):
        self.tmp.cleanup()

    def test_columns(self):
        self.assertEqual(feature_columns("v4"), VISIBLE_V3 + CHAIN_DEGREE)
        self.assertEqual(feature_columns("v4a"), VISIBLE_V3 + CHAIN_ASOF)
        self.assertEqual(len(CHAIN_DEGREE), 18)
        self.assertEqual(len(CHAIN_ASOF), 21)
        self.assertEqual(feature_columns("v5"), VISIBLE_V3 + CHAIN_DEGREE + CHAIN_ACTIVITY)
        self.assertEqual(len(CHAIN_ACTIVITY), 15)
        self.assertEqual(len(set(feature_columns("v5"))), len(feature_columns("v5")))

    def test_v5_reads_its_own_table_with_negative_values(self):
        names = CHAIN_DEGREE + CHAIN_ACTIVITY
        values = np.full((1, len(names)), 2.0)
        values[0, names.index("cs_sender_mean_lograte")] = -3.0  # log rate is negative for slow addresses
        _write_table(self.root, "chain_degree_v2.npz", ["addrA"], names, values)
        base = self.root / "train"
        self.assertEqual(chain_table_path(base, "v5").name, "chain_degree_v2.npz")
        row = chain_rows(base, "v5", ["addrA"])[0]
        self.assertEqual(list(row), names)
        self.assertEqual(row["cs_sender_mean_lograte"], -3.0)
        tensor = chain_feature_tensor(base, "v5", ["addrA"])
        self.assertEqual(tuple(tensor.shape), (1, 33))
        self.assertAlmostEqual(float(tensor[0, names.index("cs_sender_mean_lograte")]), -float(np.log1p(3.0)), places=5)

    def test_rows_follow_the_requested_order_and_names(self):
        base = self.root / "train"
        self.assertEqual(chain_table_path(base, "v4"), self.root.resolve() / "chain_features" / "chain_degree_v1.npz")
        rows = chain_rows(base, "v4", ["addrA", "addrB"])
        self.assertEqual(list(rows[0]), CHAIN_DEGREE)
        last = CHAIN_DEGREE[-1]  # stored first
        self.assertEqual(rows[0][last], self.values[1, 0])
        self.assertEqual(rows[1][last], self.values[0, 0])
        self.assertEqual(rows[0][CHAIN_DEGREE[0]], self.values[1, -1])

    def test_missing_address_table_or_column_fail(self):
        base = self.root / "train"
        with self.assertRaises(KeyError):
            chain_rows(base, "v4", ["addrA", "unknown"])
        with self.assertRaises(FileNotFoundError):
            chain_rows(base, "v4a", ["addrA"])
        _write_table(self.root, "chain_asof_v1.npz", ["addrA"], CHAIN_ASOF[:-1], np.zeros((1, len(CHAIN_ASOF) - 1)))
        with self.assertRaises(ValueError):
            chain_rows(base, "v4a", ["addrA"])

    def test_tensor_is_finite_and_scaled(self):
        tensor = chain_feature_tensor(self.root / "train", "v4", ["addrC", "addrA"])
        self.assertEqual(tuple(tensor.shape), (2, len(CHAIN_DEGREE)))
        self.assertTrue(np.isfinite(tensor.numpy()).all())
        self.assertEqual(float(tensor[0, -1]), 0.0)  # NaN -> 0
        self.assertAlmostEqual(float(tensor[1, -1]), float(np.log1p(self.values[1, 0])), places=5)

    def test_feature_table_merges_v3_rows_with_the_chain_table(self):
        keys = [("addrA", 10, 1), ("addrC", 11, 2)]
        cache_dir = Path(self.tmp.name) / "cache"
        cache_dir.mkdir()
        with open(cache_dir / "tabular_v3.pkl", "wb") as handle:
            pickle.dump({keys[0]: {"n_nodes": 3.0}, keys[1]: {"n_nodes": 5.0}}, handle)
        dataset = SimpleNamespace(cache=SimpleNamespace(dir=cache_dir), keys=keys, base_dir=str(self.root / "train"))
        rows = feature_table(dataset, feature_set="v4")
        self.assertEqual(rows[0]["n_nodes"], 3.0)
        self.assertEqual(rows[1][CHAIN_DEGREE[0]], self.values[2, -1])
        matrix, columns = to_matrix(rows, False, "v4")
        self.assertEqual(matrix.shape, (2, len(VISIBLE_V3) + len(CHAIN_DEGREE)))
        self.assertEqual(columns[-1], CHAIN_DEGREE[-1])
        self.assertTrue(np.isnan(matrix[1, -1]))  # stays missing for the tree model


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np

from dataset.graph_cache import prune_digest
from evaluation.graph_meta import component_summary, components, era_bin, heights, kept_keys, shared_rows


class ComponentTests(unittest.TestCase):
    def test_components_join_graphs_sharing_a_transaction(self):
        sets = [np.array([1, 2], np.uint64), np.array([2, 3], np.uint64), np.array([3], np.uint64),
                np.array([9], np.uint64), np.array([], np.uint64), np.array([10, 11], np.uint64),
                np.array([11], np.uint64)]
        labels, sizes = components(sets)
        self.assertEqual(sizes.tolist(), [3, 2, 1, 1])
        self.assertEqual(len({labels[0], labels[1], labels[2]}), 1)
        self.assertEqual(labels[0], 0)  # the largest component gets id 0
        self.assertEqual(labels[5], labels[6])
        self.assertNotEqual(labels[3], labels[4])

    def test_summary(self):
        sizes = np.array([3, 1, 1])
        out = component_summary(sizes, [1, 0, 0, 1, 0], np.array([0, 0, 0, 1, 2]))
        self.assertEqual(out["graphs"], 5)
        self.assertAlmostEqual(out["largest_share"], 0.6)
        self.assertAlmostEqual(out["effective_components"], 25 / 11)
        self.assertEqual(out["largest_anomalies"], 1)
        self.assertEqual(out["anomalies_in_components_with_both_classes"], 1)


class KeyTests(unittest.TestCase):
    def test_pruned_train_graph_uses_pruned_record(self):
        exclude = np.array([5, 7], dtype=np.uint64)
        index = [("a", 10, 1), ("a", 10, 1, prune_digest(exclude)), ("b", 20, 2), ("c", 30, 3)]
        keys = kept_keys(index, {"train": ["a", "b"], "test": ["c"]}, {"a": exclude})
        self.assertEqual(keys["train"], [("a", 10, 1, prune_digest(exclude)), ("b", 20, 2)])
        self.assertEqual(keys["test"], [("c", 30, 3)])

    def test_missing_pruned_record_raises(self):
        with self.assertRaises(KeyError):
            kept_keys([("a", 10, 1)], {"train": ["a"]}, {"a": np.array([5], np.uint64)})


class HelperTests(unittest.TestCase):
    def test_era_bin_matches_time_match(self):
        from evaluation.time_match import matched_weights

        years = np.array([2012.5, 2013.1, 2016.9, 2024.2, np.nan])
        self.assertEqual(era_bin(years).tolist(), [0, 1, 4, 11, -1])
        # whites in the same bin as an anomaly get a non-zero weight
        w = matched_weights(np.array([1, 0]), np.array([2016.2, 2016.8]))
        self.assertGreater(w[1], 0)

    def test_heights(self):
        times = np.array([0, 10, 5, 20, 30], dtype=float)  # header times are not monotonic
        self.assertEqual(heights(np.array([12.0, 30.0, np.nan]), times)[:2].tolist(), [2.0, 4.0])
        self.assertTrue(np.isnan(heights(np.array([np.nan]), times)[0]))

    def test_shared_rows_without_train_hashes(self):
        self.assertEqual(shared_rows("test", np.zeros(0, np.uint64)), {})


class WriteTableTests(unittest.TestCase):
    def test_npz_one_array_per_column(self):
        import tempfile
        from pathlib import Path

        from evaluation.graph_meta import write_table

        rows = [{"graph_id": "a", "split": "test", "no_overlap": True, "component_id": 0, "year_med": 2016.5},
                {"graph_id": "b", "split": "train", "no_overlap": None, "component_id": 3, "year_med": float("nan")}]
        with tempfile.TemporaryDirectory() as tmp:
            written = write_table(rows, ["graph_id", "split", "no_overlap", "component_id", "year_med"],
                                  Path(tmp) / "graph_meta.parquet")
            z = np.load(Path(tmp) / "graph_meta.npz", allow_pickle=False)
            self.assertIn(str(Path(tmp) / "graph_meta.npz"), written)
            self.assertEqual(z["graph_id"].tolist(), ["a", "b"])
            self.assertEqual(z["no_overlap"].tolist(), [1, -1])
            self.assertEqual(z["component_id"].dtype, np.int64)
            self.assertTrue(np.isnan(z["year_med"][1]))


class ExportTests(unittest.TestCase):
    def test_feature_matrix_kept_as_float64(self):
        import tempfile
        from pathlib import Path

        from evaluation.graph_meta import _save

        x = np.array([[0.1 + 1e-12, np.nan], [3.0, 2.0 ** -40]])
        with tempfile.TemporaryDirectory() as tmp:
            _save(Path(tmp), "v1", "test", [("a", 1, 1), ("b", 2, 2)], x, ["c1", "c2"], False, ["white", "princetonCerber"])
            z = np.load(Path(tmp) / "v1_test.npz", allow_pickle=False)
            self.assertEqual(z["X"].dtype, np.float64)
            np.testing.assert_array_equal(z["X"], x)  # bit-identical, NaN in place
            self.assertEqual(z["raw_labels"].tolist(), ["white", "princetonCerber"])
            self.assertEqual(z["names"].tolist(), ["a", "b"])


if __name__ == "__main__":
    unittest.main()

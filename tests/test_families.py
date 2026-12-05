import math
import unittest

import numpy as np

from evaluation.families import family_of, family_report, family_weights, in_group, source_of


class FamilyTest(unittest.TestCase):
    def test_family_and_source(self):
        self.assertEqual(family_of("princetonLocky"), "Locky")
        self.assertEqual(family_of("ransomwhereLocky"), "Locky")
        self.assertEqual(family_of("ransomwhereUnlabeled"), "ransomwhereUnlabeled")
        self.assertEqual(family_of("white"), "white")
        self.assertEqual(source_of("montrealCryptXXX"), "montreal")
        self.assertEqual(family_of("ransomware"), "ransomware")

    def test_groups(self):
        group = ["source:ransomwhere", "-Locky"]
        self.assertTrue(in_group("ransomwhereConti", group))
        self.assertFalse(in_group("ransomwhereLocky", group))
        self.assertFalse(in_group("princetonCerber", group))
        self.assertTrue(in_group("princetonCerber", ["Cerber"]))
        self.assertFalse(in_group("white", ["source:ransomwhere"]))

    def test_weights_balance_families_and_keep_the_anomaly_total(self):
        labels = ["princetonCerber"] * 8 + ["ransomwhereConti"] * 2 + ["white"] * 5
        weights = np.array(family_weights(labels, power=1.0))
        cerber, conti, white = weights[:8], weights[8:10], weights[10:]
        self.assertAlmostEqual(cerber.sum(), conti.sum())
        self.assertAlmostEqual(weights[:10].mean(), 1.0)
        self.assertTrue(np.all(white == 1.0))
        self.assertEqual(family_weights(labels), [1.0] * len(labels))
        capped = np.array(family_weights(labels, cap=2))
        self.assertAlmostEqual(capped[:8].sum(), capped[8:10].sum())

    def test_report(self):
        labels = ["princetonCerber"] * 3 + ["ransomwhereConti"] * 2 + ["white"] * 4
        scores = [0.9, 0.8, 0.95, 0.3, 0.7, 0.1, 0.2, 0.6, 0.05]
        report = family_report(labels, scores, threshold=0.5, dominant=("Cerber",), min_count=1)
        self.assertEqual(report["per_family"]["Cerber"]["recall"], 1.0)
        self.assertEqual(report["per_family"]["Conti"]["recall"], 0.5)
        self.assertAlmostEqual(report["false_alarm_rate"], 0.25)
        self.assertEqual(report["per_family"]["Cerber"]["ap_vs_white"], 1.0)
        # Without Cerber only Conti (0.3, 0.7) against the whites remains.
        self.assertLess(report["ap_without_dominant"], report["ap"])
        self.assertTrue(math.isclose(report["macro_recall"], 0.75))


class TabularFeatureTest(unittest.TestCase):
    def test_record_features(self):
        import tempfile
        from pathlib import Path

        from dataset.graph_cache import build_record
        from models.tabular.features import VISIBLE, record_features, to_matrix
        from utils.graph import GraphHelper
        import logging

        helper = GraphHelper(logging.getLogger("test"))
        transactions = [
            {"hash": "a" * 64, "time": 1_500_000_000, "fee": 10, "size": 250,
             "inputs": [{"prev_out": {"addr": "sender", "value": 110}}],
             "out": [{"addr": "target", "value": 100}]},
            {"hash": "b" * 64, "time": 1_500_003_600, "fee": 5, "size": 200,
             "inputs": [{"prev_out": {"addr": "target", "value": 100}}],
             "out": [{"addr": "other", "value": 95}]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "target.gexf"
            helper.save_transaction_graph_to_gexf(helper.build_transaction_graph(transactions), path, "white")
            record, _ = build_record(path, "target", None, 42)
        features = record_features(record)
        self.assertEqual(features["n_tx"], 2)
        self.assertEqual(features["tgt_spend_deg"], 1)
        self.assertEqual(features["tgt_recv_deg"], 1)
        self.assertEqual(features["tgt_balance_zero"], 1.0)
        matrix, columns = to_matrix([features])
        self.assertEqual(columns, VISIBLE)
        self.assertEqual(matrix.shape, (1, len(VISIBLE)))
        self.assertNotIn("year_first", columns)


if __name__ == "__main__":
    unittest.main()

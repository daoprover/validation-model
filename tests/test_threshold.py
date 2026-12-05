import json
import os
import tempfile
import unittest

import numpy as np

from models.gnn.gat.threshold import choose_threshold, resolve_threshold, threshold_for_recall, threshold_log_path
from tester.tester import Tester


class ChooseThresholdTest(unittest.TestCase):
    def test_picks_the_max_f1_threshold_and_reports_argmax(self):
        y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0])
        scores = np.array([0.95, 0.9, 0.8, 0.7, 0.6, 0.3, 0.2, 0.1])
        result = choose_threshold(y_true, scores)
        self.assertAlmostEqual(result["chosen"]["threshold"], 0.8)
        self.assertEqual(result["chosen"]["f1"], 1.0)
        self.assertEqual(result["chosen"]["false_positives"], 0)
        self.assertEqual(result["argmax"]["false_positives"], 2)
        self.assertEqual(result["argmax"]["threshold"], 0.5)

    def test_needs_both_classes(self):
        with self.assertRaises(ValueError):
            choose_threshold([1, 1], [0.2, 0.9])


class ThresholdForRecallTest(unittest.TestCase):
    def test_highest_threshold_reaching_the_recall(self):
        y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        scores = np.array([0.9, 0.8, 0.4, 0.2, 0.7, 0.3, 0.1, 0.05])
        self.assertAlmostEqual(threshold_for_recall(y_true, scores, 0.75)["threshold"], 0.4)
        self.assertAlmostEqual(threshold_for_recall(y_true, scores, 0.7)["threshold"], 0.4)
        full = threshold_for_recall(y_true, scores, 1.0)
        self.assertAlmostEqual(full["threshold"], 0.2)
        self.assertEqual((full["recall"], full["false_positives"]), (1.0, 2))
        with self.assertRaises(ValueError):
            threshold_for_recall(y_true, scores, 0.0)


class ResolveThresholdTest(unittest.TestCase):
    def test_values_and_auto(self):
        self.assertIsNone(resolve_threshold(None, "x/best.pt"))
        self.assertEqual(resolve_threshold(0.7, "x/best.pt"), 0.7)
        with self.assertRaises(ValueError):
            resolve_threshold("high", "x/best.pt")
        with tempfile.TemporaryDirectory() as directory:
            model_path = os.path.join(directory, "best.pt")
            with self.assertRaises(ValueError):
                resolve_threshold("auto", model_path)
            with open(threshold_log_path(model_path), "a") as handle:
                for value, path in ((0.6, model_path), (0.8, model_path), (0.1, os.path.join(directory, "final.pt"))):
                    handle.write(json.dumps({"model_path": path, "chosen": {"threshold": value}}) + "\n")
            self.assertEqual(resolve_threshold("auto", model_path), 0.8)


class PredictTest(unittest.TestCase):
    def test_threshold_moves_the_decision(self):
        probs = np.array([[0.4, 0.6], [0.7, 0.3], [0.55, 0.45]])
        np.testing.assert_array_equal(Tester.predict(probs, 0), [1, 0, 0])
        np.testing.assert_array_equal(Tester.predict(probs, 0, 0.6), [1, 0, 1])
        np.testing.assert_array_equal(Tester.predict(probs, 1, 0.6), [1, 0, 0])



class PrecisionCriterionTest(unittest.TestCase):
    def test_f05_picks_a_higher_threshold_than_f1(self):
        import numpy as np

        from models.gnn.gat.threshold import choose_threshold

        rng = np.random.default_rng(0)
        y = np.r_[np.ones(300), np.zeros(700)].astype(int)
        scores = np.r_[rng.beta(4, 2, 300), rng.beta(2, 4, 700)]
        f1 = choose_threshold(y, scores, "f1")["chosen"]
        f05 = choose_threshold(y, scores, "f0.5")["chosen"]
        self.assertGreater(f05["threshold"], f1["threshold"])
        self.assertGreater(f05["precision"], f1["precision"])
        with self.assertRaises(ValueError):
            choose_threshold(y, scores, "f2")

if __name__ == "__main__":
    unittest.main()

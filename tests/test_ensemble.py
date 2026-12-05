import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


class EnsembleTest(unittest.TestCase):
    def test_stacking_beats_a_noisy_member_and_never_fits_on_test(self):
        from evaluation import ensemble

        rng = np.random.default_rng(1)
        data = {}
        for split, count in (("valid", 600), ("test", 600)):
            labels = ["white"] * (count // 2) + ["princetonLocky"] * (count // 4) + ["realcatsBlackmailScam"] * (count // 4)
            y = np.array([label != "white" for label in labels], dtype=float)
            good = 1 / (1 + np.exp(-(3 * y - 1.5 + rng.normal(0, 1, count))))
            other = 1 / (1 + np.exp(-(3 * y - 1.5 + rng.normal(0, 1, count))))
            noise = rng.uniform(size=count)
            names = [f"{split}-{i}" for i in range(count)]
            data[split] = {"good": (names, labels, good), "other": (names, labels, other), "noise": (names, labels, noise)}

        def fake(member, split, logger):
            return data[split][member["name"]]

        with tempfile.TemporaryDirectory() as directory, mock.patch.object(ensemble, "member_scores", fake):
            config = {"version": "e_test", "output_dir": directory, "threshold_criterion": "f0.5",
                      "dominant_families": ["Locky"], "min_family_count": 5, "time_matched": False,
                      "members": [{"name": name, "kind": "gnn", "hyperparams": "-"} for name in ("good", "other", "noise")]}
            result = ensemble.run_ensemble(config, logging.getLogger("ensemble-test"))
            stacked = result["stacked"]["test"]["roc_auc"]
            self.assertGreater(stacked, result["members"]["good"]["test"]["roc_auc"])
            self.assertLess(abs(result["weights"]["noise"]), abs(result["weights"]["good"]))
            saved = json.loads((Path(directory) / "e_test" / "result.json").read_text())
            self.assertEqual(saved["threshold"], result["threshold"])
            with self.assertRaises(FileExistsError):
                ensemble.run_ensemble(config, logging.getLogger("ensemble-test"))
            self.assertNotIn("review_band", result)

            config = {**config, "version": "e_review", "review_recall": 1.0}
            result = ensemble.run_ensemble(config, logging.getLogger("ensemble-test"))
            band = result["review_band"]
            self.assertLessEqual(band["test"]["review_threshold"], result["threshold"])
            self.assertGreaterEqual(band["valid_cv"]["recall_flag_or_review"], 1.0)
            self.assertGreater(band["test"]["recall_flag_or_review"], band["test"]["recall_flag"])
            self.assertAlmostEqual(band["test"]["recall_flag"], result["stacked"]["test"]["at_threshold"]["recall"])
            self.assertEqual(sum(t["graphs"] for t in band["test"]["tiers"].values()), 600)
            self.assertEqual(set(band["test"]["by_category"]), {"ransomware", "extortion"})
            saved = np.load(Path(directory) / "e_review" / "scores_test.npz")
            flagged = saved["scores"] >= result["threshold"]
            self.assertTrue((saved["tiers"][flagged] == "flag").all())
            self.assertEqual(int((saved["tiers"] == "review").sum()), band["test"]["tiers"]["review"]["graphs"])


if __name__ == "__main__":
    unittest.main()


class TimeMatchTest(unittest.TestCase):
    def test_an_era_only_score_is_neutral_after_matching(self):
        from sklearn.metrics import roc_auc_score

        from evaluation.time_match import matched_weights, time_matched_metrics

        rng = np.random.default_rng(0)
        years = np.r_[rng.choice([2016.5, 2017.5], 400), rng.choice([2014.5, 2016.5, 2017.5, 2021.5], 1600)]
        y = np.r_[np.ones(400), np.zeros(1600)].astype(int)
        era_score = np.isin(years, [2016.5, 2017.5]).astype(float) + rng.normal(0, 0.01, 2000)
        self.assertGreater(roc_auc_score(y, era_score), 0.7)
        self.assertAlmostEqual(time_matched_metrics(y, era_score, years)["roc_auc"], 0.5, delta=0.05)
        weights = matched_weights(y, years)
        self.assertTrue((weights[y == 1] == 1).all())
        self.assertEqual(weights[(y == 0) & (years == 2021.5)].sum(), 0.0)

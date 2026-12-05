"""Re-validation harness: metrics, shared-draw bootstrap, fold modes and legacy stacker equivalence."""

import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

LABELS = ("white", "princetonLocky", "princetonCerber", "ransomwhereConti", "realcatsBlackmailScam")


def synthetic(n, seed, anomaly_share=0.3):
    rng = np.random.default_rng(seed)
    labels = np.where(rng.uniform(size=n) < anomaly_share, rng.choice(LABELS[1:], size=n), "white").tolist()
    y = np.array([label != "white" for label in labels], dtype=int)
    years = np.where(y == 1, rng.choice([2016.4, 2017.2, 2020.5], size=n), rng.uniform(2013, 2025, size=n))
    return labels, y, years, rng


class MetricsTest(unittest.TestCase):
    def test_era_weights_match_time_match_and_resampling(self):
        from evaluation import metrics as M
        from evaluation.time_match import matched_weights, time_matched_metrics

        labels, y, years, rng = synthetic(400, 1)
        s = rng.uniform(size=400) + 0.3 * y
        bins = M.era_bins(years)
        np.testing.assert_allclose(M.era_weights(y, bins), matched_weights(y, years))
        self.assertAlmostEqual(M.era_neutral(y, s, bins)["average_precision"],
                               time_matched_metrics(y, s, years)["average_precision"], places=12)
        # integer multiplicities == metric of the duplicated (resampled) set
        w = rng.integers(0, 3, size=400).astype(float)
        index = np.repeat(np.arange(400), w.astype(int))
        expected = average_precision_score(y[index], s[index], sample_weight=matched_weights(y[index], years[index]))
        self.assertAlmostEqual(M.ap(y, s, M.era_weights(y, bins, w)), expected, places=12)
        self.assertAlmostEqual(M.ap(y, s, w), average_precision_score(y[index], s[index]), places=12)
        self.assertAlmostEqual(M.roc_auc(y, s, w), roc_auc_score(y[index], s[index]), places=12)

    def test_operating_point_metrics(self):
        from evaluation import metrics as M

        y = np.array([1, 1, 0, 1, 0, 0, 0, 1, 0, 0])
        s = np.array([.9, .8, .7, .6, .5, .4, .3, .2, .1, .05])
        self.assertEqual(M.anomalies_at_false_alarms(y, s, 0), 2)
        self.assertEqual(M.anomalies_at_false_alarms(y, s, 1), 3)
        self.assertEqual(M.anomalies_at_false_alarms(y, s, 6), 4)
        tied = np.array([.9, .7, .7, .6, .5, .4, .3, .2, .1, .05])  # anomaly tied with the first white
        self.assertEqual(M.anomalies_at_false_alarms(y, tied, 0), 1)
        rates = M.recall_at_false_alarm_rates(y, s, (0.0, 1 / 6, 1.0))
        self.assertEqual(rates["0.0"], 0.5)
        self.assertEqual(rates[str(1 / 6)], 0.75)
        self.assertEqual(rates["1.0"], 1.0)
        at = M.rates_at(y, s, 0.55)
        self.assertEqual((at["true_positives"], at["false_positives"]), (3, 1))
        self.assertAlmostEqual(at["false_alarm_rate"], 1 / 6)
        self.assertAlmostEqual(M.precision_at_base_rate(0.6066, 0.008868)["0.01"], 0.409, places=3)
        self.assertEqual(len(M.FALSE_ALARM_RATES), 10)

    def test_calibration_brier_years_groups(self):
        from evaluation import metrics as M
        from evaluation.families import family_report

        y = np.array([0, 0, 1, 1])
        s = np.array([0.05, 0.15, 0.85, 0.95])
        self.assertAlmostEqual(M.brier(y, s), (0.05 ** 2 + 0.15 ** 2 + 0.15 ** 2 + 0.05 ** 2) / 4)
        table = M.calibration_table(y, s)
        self.assertEqual([b["graphs"] for b in table["bins"]], [1, 1, 0, 0, 0, 0, 0, 0, 1, 1])
        self.assertAlmostEqual(table["expected_calibration_error"], 0.1)
        years = np.array([2016.9, 2017.1, 2016.2, 2017.9])
        by_year = M.recall_by_year(y, s, 0.9, years)
        self.assertEqual(by_year, {"2016": {"anomalies": 1, "recall": 0.0}, "2017": {"anomalies": 1, "recall": 1.0}})

        labels, y, years, rng = synthetic(600, 2)
        s = rng.uniform(size=600) + 0.4 * y
        report = family_report(labels, s, 0.7, ("Cerber", "Locky"), 10)
        fams = M.families(labels)
        self.assertAlmostEqual(M.macro_family_ap(y, s, fams, 10), report["macro_ap"], places=12)
        self.assertAlmostEqual(M.without_groups(y, s, fams, ("Cerber", "Locky")), report["ap_without_dominant"], places=12)
        cats = M.by_group(y, s, 0.7, M.categories(labels))
        self.assertIn("ransomware", cats)
        self.assertEqual(sum(v["n"] for v in cats.values()), int(y.sum()))


class BootstrapTest(unittest.TestCase):
    def test_shared_draws_and_cluster_resampling(self):
        from evaluation import bootstrap as boot

        n = 30
        clusters = np.repeat(np.arange(10), 3)
        seen = {"a": [], "b": []}

        def record(name):
            def f(s, w):
                seen[name].append(w.copy())
                return float(w.sum())
            return f

        draws = boot.make_draws(n, 25, seed=7, cluster_ids=clusters)
        boot.run({"a": np.zeros(n)}, {"w": record("a")}, draws)
        boot.run({"b": np.ones(n)}, {"w": record("b")}, draws)
        for wa, wb in zip(seen["a"], seen["b"]):
            np.testing.assert_array_equal(wa, wb)  # every model sees identical resamples
            self.assertEqual(wa.sum(), n)  # 10 clusters of 3 drawn 10 times
            np.testing.assert_array_equal(wa.reshape(10, 3).min(axis=1), wa.reshape(10, 3).max(axis=1))
        iid = boot.make_draws(n, 25, seed=7)
        self.assertTrue(all(iid.weights(b).sum() == n for b in range(25)))
        again = boot.make_draws(n, 25, seed=7)
        np.testing.assert_array_equal(iid.indices, again.indices)

    def test_save_load_summary_and_effective_clusters(self):
        from evaluation import bootstrap as boot

        names = [f"g{i}" for i in range(12)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "draws.npz"
            first = boot.draws_for(12, "cluster", path, 40, 3, np.arange(12) // 4, names)
            second = boot.draws_for(12, "cluster", path, 40, 99, None, names)  # reloaded, seed ignored
            np.testing.assert_array_equal(first.indices, second.indices)
            with self.assertRaises(ValueError):
                boot.load_draws(path, names[::-1])
        self.assertAlmostEqual(boot.cluster_summary([0, 0, 1, 1])["effective_clusters"], 2.0)
        self.assertAlmostEqual(boot.cluster_summary([0, 0, 0, 1])["effective_clusters"], 1.6)
        dist = {"a": {"ap": np.array([0.5, 0.6, 0.7])}, "b": {"ap": np.array([0.4, 0.5, 0.6])}}
        out = boot.summarize(dist, {"a": {"ap": 0.6}, "b": {"ap": 0.5}}, [("a", "b")])
        self.assertAlmostEqual(out["differences"]["a - b"]["ap"]["mean"], 0.1)
        self.assertAlmostEqual(out["differences"]["a - b"]["ap"]["point"], 0.1)


class StackerTest(unittest.TestCase):
    def _members(self, seed=3):
        data = {}
        rng = np.random.default_rng(seed)
        for split, count in (("valid", 500), ("test", 500)):
            labels, y, _, _ = synthetic(count, seed + (split == "test"))
            columns = {name: 1 / (1 + np.exp(-(scale * y - scale / 2 + rng.normal(0, 1, count))))
                       for name, scale in (("good", 3.0), ("other", 2.0), ("noise", 0.0))}
            columns["noise"] = rng.uniform(size=count)
            names = [f"{split}-{i}" for i in range(count)]
            data[split] = {k: (names, labels, v) for k, v in columns.items()}
        return data

    def test_legacy_mode_equals_published_ensemble_code(self):
        from evaluation import ensemble, revalidate

        data = self._members()
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(ensemble, "member_scores", lambda m, s, l: data[s][m["name"]]):
            config = {"version": "e_eq", "output_dir": directory, "threshold_criterion": "f0.5", "review_recall": 0.9,
                      "min_family_count": 5, "time_matched": False,
                      "members": [{"name": n, "kind": "gnn", "hyperparams": "-"} for n in ("good", "other", "noise")]}
            published = ensemble.run_ensemble(config, logging.getLogger("eq"))
            stored = np.load(Path(directory) / "e_eq" / "scores_test.npz")
        x = {s: np.stack([revalidate.logit(data[s][n][2]) for n in ("good", "other", "noise")], axis=1) for s in data}
        y = {s: np.array([label != "white" for label in data[s]["good"][1]], dtype=int) for s in data}
        fit = revalidate.stack(x["valid"], y["valid"], x["test"], "legacy", criterion="f0.5", review_recall=0.9)
        self.assertEqual(fit["threshold"], published["threshold"])
        self.assertEqual(fit["review_threshold"], published["review_band"]["test"]["review_threshold"])
        np.testing.assert_array_equal(fit["test"], stored["scores"])
        self.assertEqual([round(c, 4) for c in fit["coef"]], list(published["weights"].values()))
        self.assertAlmostEqual(float(average_precision_score(y["valid"], fit["oof"])),
                               published["stacked"]["valid_cv"]["average_precision"], places=12)

    def test_group_folds_keep_groups_whole_and_oof_is_out_of_fold(self):
        from sklearn.linear_model import LogisticRegression

        from evaluation import revalidate

        rng = np.random.default_rng(5)
        n = 600
        groups = rng.integers(0, 80, size=n)
        y = (rng.uniform(size=n) < 0.25).astype(int)
        fold_id = revalidate.make_fold_ids(y, groups)
        self.assertEqual(set(fold_id), set(range(5)))
        for g in np.unique(groups):
            self.assertEqual(len(set(fold_id[groups == g])), 1)  # no group is split
        for k in range(5):
            self.assertTrue(0 < y[fold_id == k].sum() < (fold_id == k).sum())
        x = np.stack([y + rng.normal(0, 1, n), rng.normal(0, 1, n)], axis=1)
        fit = revalidate.stack(x, y, x[:10], "group_oof", fold_id)
        held = fold_id == 2
        expected = LogisticRegression(C=1.0, max_iter=1000).fit(x[~held], y[~held]).predict_proba(x[held])[:, 1]
        np.testing.assert_allclose(fit["oof"][held], expected)
        legacy = revalidate.stack(x, y, x[:10], "legacy")
        np.testing.assert_array_equal(fit["test"], legacy["test"])  # same final fit, only thresholds differ
        with tempfile.TemporaryDirectory() as directory:
            names = [f"v{i}" for i in range(n)]
            path = Path(directory) / "fold_ids.npz"
            first = revalidate.fold_ids_for(names, y, groups, path)
            second = revalidate.fold_ids_for(names, y, rng.integers(0, 3, size=n), path)  # reused, not redrawn
            np.testing.assert_array_equal(first, second)
            with self.assertRaises(ValueError):
                revalidate.fold_ids_for(names[::-1], y, groups, path)


class HarnessTest(unittest.TestCase):
    def _write_member(self, root, name, data):
        run = Path(root) / "runs" / name
        run.mkdir(parents=True)
        hyperparams = Path(root) / f"{name}.json"
        hyperparams.write_text(json.dumps({"meta": {"version": name},
                                           "training": {"checkpoint_dir": str(Path(root) / "runs")}}))
        for split, (names, labels, scores) in data.items():
            np.savez(run / f"scores_{split}.npz", names=np.array(names), labels=np.array(labels), scores=scores)
        return {"name": name, "kind": "tabular", "hyperparams": str(hyperparams)}

    def test_missing_scores_fail_loudly(self):
        from evaluation import revalidate

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(revalidate.MissingScores):
                revalidate.load_scores(Path(directory) / "scores_test.npz")
            member = self._write_member(directory, "m", {"valid": (["a"], ["white"], np.array([0.1]))})
            config = Path(directory) / "e.json"
            config.write_text(json.dumps({"version": "e", "output_dir": directory, "members": [member]}))
            with self.assertRaises(revalidate.MissingScores):  # test scores missing: no re-scoring fallback
                revalidate.ensemble_model({"id": "e", "config": str(config)})

    def test_evaluate_group_oof_end_to_end(self):
        from evaluation import revalidate

        data = StackerTest()._members(seed=11)
        with tempfile.TemporaryDirectory() as directory:
            members = [self._write_member(directory, name, {s: data[s][name] for s in data})
                       for name in ("good", "other", "noise")]
            config = Path(directory) / "e.json"
            config.write_text(json.dumps({"version": "e", "output_dir": directory, "threshold_criterion": "f0.5",
                                          "review_recall": 0.9, "members": members}))
            meta = {"graph_id": [], "split": [], "raw_label": [], "year_med": [], "louvain_id": [],
                    "component_id": [], "white_kind": [], "no_overlap": []}
            rng = np.random.default_rng(0)
            for split in ("valid", "test"):
                names, labels, _ = data[split]["good"]
                for i, (name, label) in enumerate(zip(names, labels)):
                    meta["graph_id"].append(name)
                    meta["split"].append(split)
                    meta["raw_label"].append(label)
                    meta["year_med"].append(2016.5 if label != "white" else float(rng.uniform(2013, 2025)))
                    meta["louvain_id"].append(f"{split}-L{i // 5}")
                    meta["component_id"].append(f"{split}-C0" if i < 200 else f"{split}-C{i}")  # one big component
                    meta["white_kind"].append("random" if label == "white" else "")
                    meta["no_overlap"].append(i % 4 == 0)
            meta_path = Path(directory) / "graph_meta.npz"
            np.savez(meta_path, **{k: np.array(v) for k, v in meta.items()})
            spec = {"models": [{"id": "ens", "kind": "ensemble", "config": str(config)},
                               {"id": "good", "kind": "single", "hyperparams": members[0]["hyperparams"],
                                "member_kind": "tabular"}],
                    "pairs": [["ens", "good"]]}
            out = Path(directory) / "results.json"
            artifacts = Path(directory) / "artifacts"
            results = revalidate.evaluate(spec, out, str(meta_path), "group_oof", "louvain_id", n_boot=20, seed=1,
                                          artifacts=artifacts, logger=lambda *_: None,
                                          sensitivity_columns=["component_id"])
            self.assertTrue((artifacts / "fold_ids_louvain_id.npz").exists())
            self.assertTrue((artifacts / "oof" / "ens_group_oof.npz").exists())
            test = results["models"]["ens"]["test"]
            for key in ("era_neutral", "no_overlap", "recall_by_year", "review_band", "calibration", "brier",
                        "per_category", "recall_at_false_alarm_rate", "anomalies_at_300_false_alarms",
                        "precision_at_base_rate", "white_kind_false_alarms", "macro_family_ap"):
                self.assertIn(key, test)
            self.assertIn("valid_oof", results["models"]["ens"])
            scopes = results["bootstrap"]
            self.assertEqual(scopes["test_cluster_louvain_id"]["role"], "primary")
            self.assertEqual(scopes["test_cluster_component_id"]["label"], "dominated by one cluster")
            self.assertNotIn("label", scopes["test_cluster_louvain_id"])
            self.assertIn("valid_cluster_louvain_id", scopes)  # paired bootstrap of validation OOF scores
            self.assertIn("ens - good", scopes["test_iid"]["differences"])
            self.assertTrue(out.with_name("results_metrics.csv").exists())
            self.assertTrue(out.with_name("results_bootstrap.csv").exists())


class RescoreIdentityTest(unittest.TestCase):
    def test_identical_tolerance_and_order(self):
        from evaluation import rescore_identity as R

        names = np.array(["a", "b", "c"])
        labels = np.array(["white", "princetonLocky", "white"])
        with tempfile.TemporaryDirectory() as directory:
            stored, fresh = Path(directory) / "stored.npz", Path(directory) / "fresh.npz"
            np.savez(stored, names=names, labels=labels, scores=np.array([0.1, 0.9, 0.2]))
            np.savez(fresh, names=names[::-1], labels=labels[::-1], scores=np.array([0.2, 0.9, 0.1]))
            self.assertEqual(R.compare(fresh, stored)["verdict"], "IDENTICAL")
            np.savez(fresh, names=names, labels=labels, scores=np.array([0.1, 0.9 + 1e-9, 0.2]))
            self.assertEqual(R.compare(fresh, stored)["verdict"], "DIFFERENT")
            self.assertEqual(R.compare(fresh, stored, atol=1e-8)["verdict"], "WITHIN_TOLERANCE")
            np.savez(fresh, names=np.array(["a", "b", "x"]), labels=labels, scores=np.array([0.1, 0.9, 0.2]))
            self.assertEqual(R.compare(fresh, stored)["verdict"], "DIFFERENT")
            self.assertEqual(R.main(["compare", "--fresh", str(stored), "--stored", str(stored)]), 0)
            with self.assertRaises(SystemExit):  # produce refuses to run outside a queue job
                R.main(["produce", "--hyperparams", "x.json", "--kind", "gnn", "--split", "valid", "--out", "y.npz"])


if __name__ == "__main__":
    unittest.main()

import json
import logging
import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
    __import__("torch_geometric")
    __import__("sklearn")
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch, PyG, and scikit-learn are not installed")
class GatTrainingSmokeTests(unittest.TestCase):
    def test_real_loader_forward_backward_and_checkpoint_cycle(self):
        from models.gnn.gat.model import GraphGATConv
        from models.gnn.gat.train_gat import GatTrainer
        from utils.graph import GraphHelper

        logger = logging.getLogger("training-smoke-test")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            training_directory = root / "train"
            training_directory.mkdir()
            helper = GraphHelper(logger)

            for index in range(8):
                anomaly = index % 2 == 0
                amount = 10_000 if anomaly else 10
                transaction = {
                    "hash": f"tx-{index}",
                    "time": 1_700_000_000 + index,
                    "fee": 10 if anomaly else 1,
                    "size": 250,
                    "inputs": [{"prev_out": {"addr": f"sender-{index}", "value": amount + 1}}],
                    "out": [{"addr": f"receiver-{index}", "value": amount}],
                }
                graph = helper.build_transaction_graph([transaction])
                helper.save_transaction_graph_to_gexf(
                    graph,
                    training_directory / f"graph-{index}.gexf",
                    "ransomware" if anomaly else "white",
                )

            hyperparams = SimpleNamespace(
                meta=SimpleNamespace(version="smoke"),
                dataset=SimpleNamespace(train=str(training_directory), dataset_fraction=1.0,
                                        cache_dir=str(root / "cache")),
                training=SimpleNamespace(
                    seed=42,
                    validation_split=0.25,
                    batch_size=2,
                    learning_rate=1e-3,
                    clipnorm=1.0,
                    epochs_number=30,
                    class_weighted_loss=True,
                    checkpoint_dir="runs_a",
                    log_every=0,
                ),
                testing=SimpleNamespace(batch_size=2, show_plots=False),
            )

            previous_directory = os.getcwd()
            os.chdir(root)
            try:
                result = GatTrainer(hyperparams, logger).train_gat()
                state = torch.load(result["best_model_path"], map_location="cpu", weights_only=True)
                best_info = json.loads(Path(result["run_dir"], "best.json").read_text())
                # The same run directory is resumed, never overwritten.
                resumed_result = GatTrainer(hyperparams, logger).train_gat()
                hyperparams.training.resume = False
                with self.assertRaises(FileExistsError):
                    GatTrainer(hyperparams, logger).train_gat()
                hyperparams.training.resume = True
                hyperparams.training.checkpoint_dir = "runs_b"
                repeated_result = GatTrainer(hyperparams, logger).train_gat()
                repeated_state = torch.load(
                    repeated_result["best_model_path"], map_location="cpu", weights_only=True
                )
            finally:
                os.chdir(previous_directory)

            from utils.features import edge_feature_dim

            # Default edge time feature is the paper's time-of-day label: 3 values + 4-way one-hot.
            model = GraphGATConv(in_channels=5, edge_in_channels=edge_feature_dim("time_of_day"), num_classes=2)
            model.load_state_dict(state)
            self.assertEqual(result["training_size"], 6)
            self.assertEqual(result["validation_size"], 2)
            self.assertEqual(len(result["history"]), 30)
            self.assertTrue(math.isfinite(result["best_loss"]))
            self.assertLess(
                min(item["training_loss"] for item in result["history"][1:]),
                result["history"][0]["training_loss"],
            )
            self.assertEqual(set(result["training_label_counts"]), {"anomaly", "white"})
            self.assertEqual(set(result["validation_label_counts"]), {"anomaly", "white"})
            self.assertEqual(result["history"], repeated_result["history"])
            self.assertEqual(resumed_result["history"], result["history"])
            self.assertEqual(best_info["epoch"], result["best_metric"]["epoch"])
            self.assertTrue(result["history"][best_info["epoch"]]["best"])
            for key in state:
                self.assertTrue(torch.equal(state[key], repeated_state[key]), key)

            validation_directory = root / "valid"
            validation_directory.mkdir()
            for index in range(4):
                anomaly = index % 2 == 0
                transaction = {
                    "hash": f"validation-tx-{index}",
                    "time": 1_700_100_000 + index,
                    "fee": 10 if anomaly else 1,
                    "size": 250,
                    "inputs": [{"prev_out": {"addr": f"v-sender-{index}", "value": 101}}],
                    "out": [{"addr": f"v-receiver-{index}", "value": 100}],
                }
                helper.save_transaction_graph_to_gexf(
                    helper.build_transaction_graph([transaction]),
                    validation_directory / f"graph-{index}.gexf",
                    "ransomware" if anomaly else "white",
                )

            hyperparams.dataset.valid = str(validation_directory)
            hyperparams.training.epochs_number = 1
            hyperparams.training.checkpoint_dir = "runs_c"
            os.chdir(root)
            try:
                external_result = GatTrainer(hyperparams, logger).train_gat()
            finally:
                os.chdir(previous_directory)
            self.assertEqual(external_result["training_size"], 8)
            self.assertEqual(external_result["validation_size"], 4)
            self.assertEqual(external_result["validation_source"], "directory")

            # Family balancing trains with per-graph weights; excluding the only anomaly family is rejected.
            hyperparams.training.checkpoint_dir = "runs_d"
            hyperparams.training.family_balance = {"power": 1.0, "cap": 2}
            os.chdir(root)
            try:
                balanced_result = GatTrainer(hyperparams, logger).train_gat()
                self.assertTrue(math.isfinite(balanced_result["history"][0]["training_loss"]))
                hyperparams.training.family_balance = None
                hyperparams.training.checkpoint_dir = "runs_e"
                hyperparams.training.exclude_families = ["ransomware"]
                with self.assertRaises(ValueError):
                    GatTrainer(hyperparams, logger).train_gat()
            finally:
                hyperparams.training.exclude_families = []
                os.chdir(previous_directory)

            test_directory = root / "test"
            test_directory.mkdir()
            for index in range(4):
                anomaly = index % 2 == 0
                transaction = {
                    "hash": f"test-tx-{index}",
                    "time": 1_700_200_000 + index,
                    "fee": 10 if anomaly else 1,
                    "size": 250,
                    "inputs": [{"prev_out": {"addr": f"t-sender-{index}", "value": 101}}],
                    "out": [{"addr": f"t-receiver-{index}", "value": 100}],
                }
                helper.save_transaction_graph_to_gexf(
                    helper.build_transaction_graph([transaction]),
                    test_directory / f"graph-{index}.gexf",
                    "ransomware" if anomaly else "white",
                )

            from models.gnn.gat.test_gat import TestGAT

            hyperparams.dataset.test = str(test_directory)
            hyperparams.testing.model_path = str(root / external_result["best_model_path"])
            metrics = TestGAT(hyperparams, logger).test()
            self.assertEqual(len(metrics["confusion_matrix"]), 2)
            self.assertTrue(math.isfinite(metrics["balanced_accuracy"]))
            self.assertTrue(math.isfinite(metrics["average_precision"]))
            self.assertIsNone(metrics["anomaly_threshold"])

            # Threshold tuned on a validation directory, then used by "auto".
            from models.gnn.gat.threshold import tune_threshold

            hyperparams.dataset.valid = str(test_directory)
            record = tune_threshold(hyperparams, logger)
            self.assertTrue(0.0 <= record["chosen"]["threshold"] <= 1.0)
            hyperparams.testing.anomaly_threshold = "auto"
            tuned = TestGAT(hyperparams, logger).test()
            self.assertEqual(tuned["anomaly_threshold"], record["chosen"]["threshold"])
            self.assertAlmostEqual(tuned["average_precision"], metrics["average_precision"])


if __name__ == "__main__":
    unittest.main()

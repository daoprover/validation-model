import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch_geometric.data import Batch, Data

from models.gnn.base import incoming_edge_mean
from models.gnn.gat.hyperparams import GatHyperParams, ModelParams
from models.gnn.gat.model import ARCHITECTURES, GraphGAT, build_model
from models.gnn.gat.train_gat import input_dims

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "graph_gat": ROOT / "models/gnn/gat/hyperparams.json",
    "graph_sage": ROOT / "models/gnn/sage/hyperparams.json",
    "gcn": ROOT / "models/gnn/gcn/hyperparams.json",
    "graph_sage_autoencoder": ROOT / "models/gnn/encoder/hyperparams.json",
}


def graphs(node_dim, edge_dim, sizes=(4, 6, 3)):
    torch.manual_seed(0)
    items = []
    for index, size in enumerate(sizes):
        source = torch.arange(size - 1)
        edge_index = torch.cat([torch.stack([source, source + 1]), torch.stack([source + 1, source])], dim=1)
        target_mask = torch.zeros(size, dtype=torch.bool)
        target_mask[0] = True
        items.append(Data(x=torch.randn(size, node_dim), edge_index=edge_index,
                          edge_attr=torch.randn(edge_index.size(1), edge_dim), target_mask=target_mask,
                          y=torch.tensor([index % 2])))
    return Batch.from_data_list(items)


class ArchitectureTest(unittest.TestCase):
    def test_every_config_builds_and_predicts_one_row_per_graph(self):
        for architecture, path in CONFIGS.items():
            with self.subTest(architecture=architecture):
                hyperparams = GatHyperParams(path)
                self.assertEqual(hyperparams.model.architecture, architecture)
                node_dim, edge_dim = input_dims(hyperparams)
                model = build_model(hyperparams.model, node_dim, edge_dim)
                batch = graphs(node_dim, edge_dim)
                model.train()
                out = model(batch)
                self.assertEqual(tuple(out.shape), (3, 2))
                self.assertTrue(torch.allclose(out.exp().sum(dim=1), torch.ones(3), atol=1e-5))
                loss = torch.nn.functional.nll_loss(out, batch.y)
                if model.auxiliary_loss is not None:
                    loss = loss + model.auxiliary_loss
                loss.backward()
                self.assertTrue(all(p.grad is not None for p in model.parameters() if p.requires_grad))
                model.eval()
                model(batch)
                self.assertIsNone(model.auxiliary_loss)

    def test_configs_write_to_separate_run_directories(self):
        directories = {json.loads(path.read_text())["training"]["checkpoint_dir"] for path in CONFIGS.values()}
        self.assertEqual(len(directories), len(CONFIGS))

    def test_prediction_does_not_depend_on_other_graphs_in_the_batch(self):
        # The first GCN prototype averaged over the whole batch.
        for architecture in ("gcn", "graph_sage", "graph_sage_autoencoder"):
            with self.subTest(architecture=architecture):
                model = build_model(ModelParams({"architecture": architecture, "hidden_channels": 16}), 7, 8).eval()
                batch = graphs(7, 8)
                alone = model(Batch.from_data_list([batch.get_example(1)]))
                self.assertTrue(torch.allclose(model(batch)[1], alone[0], atol=1e-5))

    def test_edge_features_reach_sage_and_gcn(self):
        for architecture in ("gcn", "graph_sage"):
            model = build_model(ModelParams({"architecture": architecture, "hidden_channels": 16}), 7, 8).eval()
            batch = graphs(7, 8)
            changed = batch.clone()
            changed.edge_attr = changed.edge_attr + 1.0
            self.assertFalse(torch.allclose(model(batch), model(changed)), architecture)

    def test_incoming_edge_mean(self):
        edge_index = torch.tensor([[0, 1, 2], [1, 1, 0]])
        edge_attr = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        expected = torch.tensor([[5.0, 6.0], [2.0, 3.0], [0.0, 0.0]])
        self.assertTrue(torch.equal(incoming_edge_mean(edge_index, edge_attr, 3), expected))

    def test_graph_gat_state_dict_format_is_unchanged(self):
        # v_4_0 checkpoints were saved before GraphGAT moved onto the shared base class.
        keys = set(GraphGAT(7, 8).state_dict())
        self.assertIn("input.weight", keys)
        self.assertIn("convs.0.att_src", keys)
        self.assertIn("norms.2.weight", keys)
        self.assertIn("head.4.bias", keys)
        self.assertEqual(sum(p.numel() for p in GraphGAT(7, 8).parameters()), 105346)

    def test_unknown_architecture(self):
        with self.assertRaises(ValueError):
            build_model(SimpleNamespace(architecture="transformer"), 7, 8)
        self.assertIn("gcn", ARCHITECTURES)



class ImprovedModelTest(unittest.TestCase):
    """Models v2: tabular graph features in the readout, GINE, and the v3 configs."""

    V3_CONFIGS = [ROOT / path for path in ("models/gnn/encoder/hyperparams_v3.json",
                                           "models/gnn/encoder/hyperparams_v3_plain.json",
                                           "models/gnn/sage/hyperparams_v3.json",
                                           "models/gnn/gine/hyperparams_v3.json",
                                           "models/gnn/gat/hyperparams_v3.json",
                                           "models/gnn/encoder/hyperparams_v3_f2.json",
                                           "models/gnn/gine/hyperparams_v3_f2.json")]

    def test_graph_features_and_gine_train_on_a_batch(self):
        from models.tabular.features import VISIBLE

        for architecture in ("graph_sage_autoencoder", "graph_sage", "graph_gine", "graph_gat", "gcn"):
            with self.subTest(architecture=architecture):
                params = ModelParams({"architecture": architecture, "hidden_channels": 16, "heads": 2,
                                      "graph_features": True})
                model = build_model(params, 7, 8)
                items = graphs(7, 8).to_data_list()
                for item in items:
                    item.graph_features = torch.randn(1, len(VISIBLE))
                batch = Batch.from_data_list(items)
                out = model.train()(batch)
                self.assertEqual(tuple(out.shape), (3, 2))
                loss = torch.nn.functional.nll_loss(out, batch.y)
                if model.auxiliary_loss is not None:
                    loss = loss + model.auxiliary_loss
                loss.backward()
                self.assertTrue(all(p.grad is not None for p in model.parameters() if p.requires_grad))
                changed = batch.clone()
                changed.graph_features = batch.graph_features + 1.0
                model.eval()
                self.assertFalse(torch.allclose(model(batch), model(changed)))
                alone = Batch.from_data_list([batch.get_example(1)])
                self.assertTrue(torch.allclose(model(batch)[1], model(alone)[0], atol=1e-5))

    def test_gine_uses_edge_features(self):
        model = build_model(ModelParams({"architecture": "graph_gine", "hidden_channels": 16}), 7, 8).eval()
        batch = graphs(7, 8)
        changed = batch.clone()
        changed.edge_attr = changed.edge_attr + 1.0
        self.assertFalse(torch.allclose(model(batch), model(changed)))

    def test_v3_configs_build_and_use_separate_run_directories(self):
        runs = set()
        for path in self.V3_CONFIGS:
            hyperparams = GatHyperParams(path)
            node_dim, edge_dim = input_dims(hyperparams)
            build_model(hyperparams.model, node_dim, edge_dim)
            self.assertTrue(hyperparams.dataset.train.endswith("split_v3/train"))
            self.assertTrue(hyperparams.dataset.prune_transactions.endswith("split_v3/prune.pkl"))
            self.assertEqual(hyperparams.testing.threshold_criterion, "f0.5")
            runs.add(hyperparams.testing.model_path)
        self.assertEqual(len(runs), len(self.V3_CONFIGS))

    V5_CONFIGS = [ROOT / f"models/gnn/{name}/hyperparams_v5_f3{seed}.json"
                  for name in ("encoder", "gine") for seed in ("", "_s43", "_s44")]

    def test_v5_configs_use_feature_set_v3_new_run_directories_and_seeds(self):
        from models.gnn.gat.model import graph_feature_channels
        from models.tabular.features import VISIBLE_V3

        runs, seeds = set(), set()
        for path in self.V5_CONFIGS:
            hyperparams = GatHyperParams(path)
            node_dim, edge_dim = input_dims(hyperparams)
            build_model(hyperparams.model, node_dim, edge_dim)
            self.assertEqual(graph_feature_channels(hyperparams.model), len(VISIBLE_V3))
            self.assertTrue(hyperparams.dataset.train.endswith("split_v4/train"))
            self.assertIn("/v5/", hyperparams.testing.model_path)
            self.assertEqual(hyperparams.training.monitor, "val_average_precision")
            runs.add(hyperparams.testing.model_path)
            seeds.add((path.parent.name, hyperparams.training.seed))
        self.assertEqual(len(runs), len(self.V5_CONFIGS))
        self.assertEqual(len(seeds), len(self.V5_CONFIGS))


class DatasetGraphFeaturesTest(unittest.TestCase):
    def test_graph_feature_tensor_is_finite_and_fixed_width(self):
        from models.tabular.features import VISIBLE, graph_feature_tensor

        record = {"x": torch.randn(4, 5), "node_type": torch.tensor([0, 1, 0, 1], dtype=torch.uint8), "target": 0,
                  "edge_index": torch.tensor([[0, 1, 0], [1, 2, 3]]), "edge_values": torch.randn(3, 3),
                  "timestamp": torch.tensor([0.0, 1.6e9, 1.6e9 + 50], dtype=torch.float64), "reference_time": 1.6e9}
        tensor = graph_feature_tensor(record)
        self.assertEqual(tuple(tensor.shape), (1, len(VISIBLE)))
        self.assertTrue(torch.isfinite(tensor).all())

if __name__ == "__main__":
    unittest.main()


class FeatureSetV2Test(unittest.TestCase):
    def test_wallet_counterparty_and_amount_features(self):
        import logging
        import math
        import tempfile

        from dataset.graph_cache import build_record
        from models.tabular.features import VISIBLE, VISIBLE_V2, graph_feature_tensor, record_features_v2, to_matrix
        from utils.graph import GraphHelper

        day = 86400
        txs = [
            {"hash": "r1", "time": 1_600_000_000, "fee": 1, "size": 100,
             "inputs": [{"prev_out": {"addr": "payer", "value": 60_000}}],
             "out": [{"addr": "target", "value": 50_000}]},
            {"hash": "r2", "time": 1_600_000_000 + day, "fee": 1, "size": 100,
             "inputs": [{"prev_out": {"addr": "payer", "value": 60_000}}],
             "out": [{"addr": "target", "value": 50_000}]},
            {"hash": "s1", "time": 1_600_000_000 + 3 * day, "fee": 1, "size": 100,
             "inputs": [{"prev_out": {"addr": "target", "value": 100_000}},
                        {"prev_out": {"addr": "wallet-mate", "value": 7_000}}],
             "out": [{"addr": "shop", "value": 90_000}, {"addr": "target", "value": 16_000}]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/target.gexf"
            helper = GraphHelper(logging.getLogger("features-v2"))
            helper.save_transaction_graph_to_gexf(helper.build_transaction_graph(txs), path, "princetonLocky")
            record, _ = build_record(path, "target")
        f = record_features_v2(record)
        self.assertAlmostEqual(f["wallet_coinputs"], math.log1p(1))
        self.assertEqual(f["wallet_multi_input_frac"], 1.0)
        self.assertEqual(f["spend_two_output_frac"], 1.0)
        self.assertEqual(f["change_reuse_frac"], 1.0)  # the spend pays change back to the target
        self.assertAlmostEqual(f["cp_senders"], math.log1p(2))  # payer, and wallet-mate via the change tx
        self.assertEqual(f["cp_repeat_sender_frac"], 0.5)  # payer pays twice
        self.assertAlmostEqual(f["span_days"], 3.0)
        self.assertAlmostEqual(f["recv_repeat_amount_frac"], 2 / 3)  # two 50,000 payments of three
        matrix, columns = to_matrix([f], feature_set="v2")
        self.assertEqual(columns, VISIBLE_V2)
        self.assertEqual(columns[:len(VISIBLE)], VISIBLE)
        self.assertEqual(tuple(graph_feature_tensor(record, "v2").shape), (1, len(VISIBLE_V2)))
        self.assertFalse(any(name.startswith("year") for name in VISIBLE_V2))


class FeatureSetV3Test(unittest.TestCase):
    def test_payer_amount_and_cash_out_features(self):
        import logging
        import math
        import tempfile

        from dataset.graph_cache import build_record
        from models.tabular.features import VISIBLE_V2, VISIBLE_V3, graph_feature_tensor, record_features_v3, to_matrix
        from utils.graph import GraphHelper

        hour, t0 = 3600, 1_600_000_000
        exchange_outputs = [{"addr": f"customer{i}", "value": 1_000} for i in range(11)]
        txs = [
            # An exchange batch withdrawal pays the target 100,000.
            {"hash": "r1", "time": t0, "fee": 1, "size": 100,
             "inputs": [{"prev_out": {"addr": "exchange", "value": 200_000}}],
             "out": [{"addr": "target", "value": 100_000}] + exchange_outputs},
            # A personal wallet (fresh payer) pays 300,000 with change.
            {"hash": "r2", "time": t0 + 2 * hour, "fee": 1, "size": 100,
             "inputs": [{"prev_out": {"addr": "victim", "value": 400_000}}],
             "out": [{"addr": "target", "value": 300_000}, {"addr": "victim-change", "value": 99_000}]},
            # 30 minutes later the target peels: 380,000 to a fresh address, 20,000 elsewhere.
            {"hash": "s1", "time": t0 + 2 * hour + 1800, "fee": 1, "size": 100,
             "inputs": [{"prev_out": {"addr": "target", "value": 400_000}}],
             "out": [{"addr": "fresh", "value": 380_000}, {"addr": "other", "value": 19_000}]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/target.gexf"
            helper = GraphHelper(logging.getLogger("features-v3"))
            helper.save_transaction_graph_to_gexf(helper.build_transaction_graph(txs), path, "giveawayScam")
            record, _ = build_record(path, "target")
        f = record_features_v3(record)
        self.assertEqual(f["recv_from_batch_frac"], 0.5)
        self.assertEqual(f["recv_from_two_output_frac"], 0.5)
        self.assertEqual(f["recv_payer_inputs_mean"], 1.0)
        self.assertAlmostEqual(f["recv_top_share"], 0.75, places=3)
        self.assertAlmostEqual(f["recv_gini"], 0.25, places=3)  # two payments, 1:3
        self.assertAlmostEqual(f["recv_first_day_share"], 1.0)
        self.assertEqual(f["spend_peel_frac"], 1.0)
        self.assertEqual(f["spend_sweep_frac"], 0.0)
        self.assertEqual(f["fast_spend_frac"], 1.0)  # spent 30 minutes after the last payment
        self.assertAlmostEqual(f["spend_latency_med_log"], math.log1p(0.5), places=4)
        self.assertAlmostEqual(f["recv_spend_ratio_log"], math.log(3 / 2))
        self.assertGreater(f["hour_entropy"], 0.0)
        for name in VISIBLE_V3:
            self.assertFalse(isinstance(f.get(name), float) and math.isnan(f[name]), name)
        matrix, columns = to_matrix([f], feature_set="v3")
        self.assertEqual(columns[:len(VISIBLE_V2)], VISIBLE_V2)
        self.assertEqual(len(set(columns)), len(columns))
        self.assertEqual(tuple(graph_feature_tensor(record, "v3").shape), (1, len(VISIBLE_V3)))
        self.assertTrue(torch.isfinite(graph_feature_tensor(record, "v3")).all())
        self.assertFalse(any(name.startswith("year") for name in VISIBLE_V3))

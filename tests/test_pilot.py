import logging
import math
import tempfile
import unittest
from pathlib import Path

from index.block_scan import merge_height_stats
from index.pilot import (choose, filter_cross_split, graph_summary, pick_second_hop, read_frames,
                         second_hop_sources, _build_task, _second_hop_extras)
from utils.bitcoin_codec import address_to_script, script_to_address

try:
    import torch
    __import__("torch_geometric")
except ImportError:
    torch = None


def _tx(name, time, inputs, outputs, fee=100):
    return {"hash": name, "time": time, "fee": fee, "size": 200,
            "inputs": [{"prev_out": {"addr": address, "value": value}} for address, value in inputs],
            "out": [{"addr": address, "value": value} for address, value in outputs]}


class AddressScriptTests(unittest.TestCase):
    def test_round_trip_for_every_standard_type(self):
        scripts = [
            bytes.fromhex("76a914" + "11" * 20 + "88ac"),  # P2PKH
            bytes.fromhex("a914" + "22" * 20 + "87"),  # P2SH
            bytes.fromhex("0014" + "33" * 20),  # P2WPKH
            bytes.fromhex("0020" + "44" * 32),  # P2WSH
            bytes.fromhex("5120" + "55" * 32),  # P2TR
        ]
        for script in scripts:
            address = script_to_address(script)
            self.assertEqual(address_to_script(address), script, address)
            self.assertEqual(address_to_script(address.upper() if address.startswith("bc1") else address), script)

    def test_invalid_addresses(self):
        valid = script_to_address(bytes.fromhex("76a914" + "11" * 20 + "88ac"))
        corrupted = valid[:-1] + ("2" if valid[-1] != "2" else "3")
        for address in (None, "", "hello", corrupted, "bc1qqqqqqqqqqqqqq", "tb1q" + "q" * 38, "0OIl"):
            self.assertIsNone(address_to_script(address), address)


class HeightStatsTests(unittest.TestCase):
    def test_merge_keeps_count_first_and_last(self):
        total = {}
        merge_height_stats(total, {b"a": [2, 10, 12]})
        merge_height_stats(total, {b"a": [1, 5, 5], b"b": [3, 20, 30]})
        merge_height_stats(total, {b"a": [4, 40, 50]})
        self.assertEqual(total, {b"a": [7, 5, 50], b"b": [3, 20, 30]})


class SelectionTests(unittest.TestCase):
    def test_choose_is_deterministic_and_order_free(self):
        items = [f"a{i}" for i in range(50)]
        self.assertEqual(choose(items, 10, 1), choose(list(reversed(items)), 10, 1))
        self.assertEqual(len(choose(items, 10, 1)), 10)
        self.assertEqual(choose(items[:3], 10, 1), sorted(items[:3]))

    def test_second_hop_sources_skip_hubs_and_unknown(self):
        summaries = {"g": {"counterparties": [("hub", 9.0), ("unknown", 8.0), ("a", 7.0), ("b", 6.0), ("c", 5.0)]}}
        stats = {"hub": (500, 1, 9), "a": (3, 1, 2), "b": (200, 1, 2), "c": (1, 1, 1)}
        self.assertEqual(second_hop_sources(summaries, stats, 2, 200), {"g": ["a", "b"]})

    def test_pick_second_hop_window_limit_and_existing(self):
        day = 86400
        transactions = [_tx(f"t{i}", 1000 + i * day, [], []) for i in range(12)]
        picked = pick_second_hop(transactions, (1000 + day, 1000 + 2 * day), 3, {"t2"}, 2)
        self.assertEqual([tx["hash"] for tx in picked], ["t1", "t3"])
        self.assertEqual(pick_second_hop(transactions, None, 3, set(), 5), [])
        window = pick_second_hop(transactions, (1000, 1000), 2, set(), 10)
        self.assertEqual([tx["hash"] for tx in window], ["t0", "t1", "t2"])

    def test_cross_split_filter(self):
        key = lambda tx: tx
        extras = {"train": {"g1": [{"hash": "x"}, {"hash": "shared"}]},
                  "valid": {"g2": [{"hash": "shared"}, {"hash": "base-test"}, {"hash": "y"}]},
                  "test": {"g3": [{"hash": "y"}, {"hash": "z"}]}}
        base = {"train": {"tr"}, "valid": {"va"}, "test": {"base-test"}}
        filtered, dropped = filter_cross_split(extras, base, key)
        self.assertEqual([tx["hash"] for tx in filtered["train"]["g1"]], ["x", "shared"])
        self.assertEqual([tx["hash"] for tx in filtered["valid"]["g2"]], ["y"])
        self.assertEqual([tx["hash"] for tx in filtered["test"]["g3"]], ["z"])
        self.assertEqual(dropped, 3)


@unittest.skipIf(torch is None, "PyTorch and PyG are not installed")
class BuildTests(unittest.TestCase):
    def setUp(self):
        from utils.graph import GraphHelper

        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.helper = GraphHelper(logging.getLogger("pilot-test"))
        self.base = [
            _tx("b1", 1_000_000, [("target", 5000)], [("cp1", 3000), ("cp2", 1900)]),
            _tx("b2", 1_100_000, [("cp3", 800)], [("target", 700)]),
        ]
        self.path = self.root / "target.gexf"
        self.helper.save_transaction_graph_to_gexf(self.helper.build_transaction_graph(self.base), str(self.path),
                                                   "realcatsBlackmailScam")

    def tearDown(self):
        self.temporary.cleanup()

    def test_summary(self):
        summary = graph_summary(str(self.path), "target", 2)
        self.assertEqual(summary["counterparties"], [("cp1", 3000.0), ("cp2", 1900.0)])
        self.assertEqual(sorted(summary["transactions"]), ["b1", "b2"])
        self.assertEqual(summary["window"], (1_000_000.0, 1_100_000.0))

    def test_build_writes_both_versions(self):
        from dataset.graph_cache import CONTEXT_KEYS, build_record, materialize, node_feature_dim

        extra = [_tx("e1", 1_050_000, [("cp1", 3000)], [("far1", 2000), ("cp2", 900)])]
        stats = {"cp1": (3, 100, 160), "cp2": (900, 50, 500), "cp3": (1, 70, 70)}
        roots = {"hop15": str(self.root / "hop15"), "hop2": str(self.root / "hop2")}
        for version in roots.values():
            Path(version, "train").mkdir(parents=True)
        import pickle
        extras_path = self.root / "target.pkl"
        with open(extras_path, "ab") as handle:
            pickle.dump(extra, handle)
        task = (str(self.path), "target", "train", str(extras_path), stats, 200, 1000, roots)
        outcome, added = _build_task(task)
        self.assertEqual((outcome, added), ("written", 2))  # e1 and far1
        self.assertEqual(_build_task(task)[0], "existing")

        hop15, _ = build_record(str(self.root / "hop15/train/target.gexf"), "target")
        hop2, meta2 = build_record(str(self.root / "hop2/train/target.gexf"), "target")
        base, _ = build_record(str(self.path), "target")
        self.assertNotIn("context", base)
        self.assertTrue(torch.equal(hop15["x"], base["x"]))  # aggregates untouched in hop1.5
        self.assertEqual(hop15["context"].shape, (base["x"].shape[0], len(CONTEXT_KEYS)))
        self.assertEqual(hop2["x"].shape[0], base["x"].shape[0] + 2)
        self.assertEqual(meta2["num_edges"], 5 + 3)  # b1: 3 edges, b2: 2, e1: 3

        hop_column = hop2["context"][:, CONTEXT_KEYS.index("hop")].tolist()
        self.assertEqual(sorted(hop_column).count(0.0), 1)  # only the target
        self.assertEqual(hop_column.count(2.0), 2)
        hub = hop15["context"][:, CONTEXT_KEYS.index("ctx_hub")].tolist()
        self.assertEqual(hub.count(1.0), 1)  # cp2 has 900 > 200 transactions
        count_column = hop15["context"][:, CONTEXT_KEYS.index("ctx_tx_count")].tolist()
        self.assertIn(round(math.log1p(3), 5), [round(v, 5) for v in count_column])

        import networkx as nx
        graph = nx.read_gexf(str(self.root / "hop2/train/target.gexf"))
        cp1 = graph.nodes["address:cp1"]
        self.assertEqual(cp1["num_transactions"], 2)  # b1 + e1
        self.assertEqual(cp1["total_sent"], 3000)
        self.assertEqual(cp1["total_received"], 3000)
        self.assertEqual(graph.nodes["address:far1"]["ctx_known"], 0)

        for mode in ("typed", "typed_context"):
            data = materialize(hop2, 0, node_features=mode)
            self.assertEqual(data.x.shape[1], node_feature_dim(mode))
        no_context = materialize(base, 0, node_features="typed_context")
        self.assertEqual(no_context.x[:, 7:].abs().sum().item(), 0.0)


class _FakeScan:
    """Stands in for ``ScanState``: shards of ``(script, tx)`` records."""

    def __init__(self, shards):
        self.shards = shards
        self.shard_count = len(shards)

    def read_shard(self, index):
        return iter(self.shards[index])

    def over_limit(self, script, max_transactions):
        return False


class ExtrasTests(unittest.TestCase):
    def test_streams_shards_and_filters_cross_split(self):
        from types import SimpleNamespace

        day = 86400
        with tempfile.TemporaryDirectory() as directory:
            config = SimpleNamespace(output_root=Path(directory), hub_limit=200, window_days=1, per_counterparty=2)
            data = {
                "scripts": {"cpA": b"A", "cpB": b"B"},
                "graphs": {
                    "g1": {"counterparties": [("cpA", 5.0)], "transactions": {"base1"}, "window": (0, day)},
                    "g2": {"counterparties": [("cpA", 1.0), ("cpB", 1.0)], "transactions": {"base2"},
                           "window": (0, day)},
                },
            }
            selection = [{"address": "g1", "split": "train"}, {"address": "g2", "split": "test"}]
            sources = {"g1": ["cpA"], "g2": ["cpA", "cpB"]}
            shards = [
                [(b"A", _tx("a1", 10, [], [])), (b"A", _tx("base2", 20, [], [])), (b"A", _tx("late", 9 * day, [], []))],
                [(b"B", _tx("b1", 30, [], [])), (b"B", _tx("a1", 10, [], [])), (b"B", _tx("b2", 40, [], []))],
            ]
            summary = _second_hop_extras(config, data, sources, _FakeScan(shards), selection,
                                         logging.getLogger("pilot-test"))
            g1 = sorted(tx["hash"] for tx in read_frames(Path(directory, "extras", "g1.pkl")))
            g2 = sorted(tx["hash"] for tx in read_frames(Path(directory, "extras", "g2.pkl")))
            # g1 (train) chooses a1 and base2, but base2 is in a test graph, so it is dropped.
            # g2 (test) chooses a1 (cpA) and the two earliest of cpB, a1 and b1 (b2 is over the limit of 2);
            # a1 is already taken by the train graph, so only b1 stays.
            self.assertEqual(g1, ["a1"])
            self.assertEqual(g2, ["b1"])
            self.assertEqual(summary, {"transactions": 2, "dropped_cross_split": 2})
            again = _second_hop_extras(config, data, sources, _FakeScan([]), selection, logging.getLogger("x"))
            self.assertEqual(again, summary)


if __name__ == "__main__":
    unittest.main()

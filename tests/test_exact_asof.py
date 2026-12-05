"""Exact as-of pass (data/models/paper/asof/exact_asof_pass.py) on a tiny synthetic chain."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Tx:
    def __init__(self, inputs, outputs):
        self.inputs, self.outputs = inputs, [(1, s) for s in outputs]
        self.spent = [(1, s) for s in inputs]


# Addresses are scripts b"A".. b"F"; b"?" has no address. Hash = a fixed number per address.
HASH = {bytes([c]): 1000 + 7 * i for i, c in enumerate(b"ABCDEF")}
BLOCKS = [  # height -> transactions (inputs, outputs)
    [Tx([], [b"A"])],                                   # 0 coinbase to A
    [Tx([b"A"], [b"B", b"C"])],                         # 1
    [],                                                 # 2 empty
    [Tx([b"B"], [b"D", b"?"]), Tx([b"C"], [b"C"])],     # 3 C pays itself
    [Tx([b"D", b"D"], [b"E"])],                         # 4 D twice as input in one tx
    [Tx([b"E"], [b"A", b"F"])],                         # 5
    [Tx([b"F"], [b"B"]), Tx([b"A"], [b"B"])],           # 6
    [Tx([b"B"], [b"C"])],                               # 7
]
END = len(BLOCKS) - 1


def brute_force(height):
    """tx / recv / first / last per address over blocks 0..height, counted the chain_degree way."""
    out = {}
    for h in range(height + 1):
        for tx in BLOCKS[h]:
            outs = {s for _, s in tx.outputs if s in HASH}
            ins = {s for _, s in tx.spent if s in HASH}
            for s in outs | ins:
                row = out.setdefault(s, {"tx": 0, "recv": 0, "first": h, "last": h})
                row["tx"] += 1
                row["last"] = h
            for s in outs:
                out[s]["recv"] += 1
    return out


class ExactAsOfTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _load("exact_asof_pass", "data/models/paper/asof/exact_asof_pass.py")
        cls.build = _load("build_node_chain_features", "data/models/v8/build_node_chain_features.py")
        cls.targets = np.array(sorted(HASH.values()) + [5000], dtype=np.uint64)  # 5000: never on the chain
        cls.row = {s: int(np.searchsorted(cls.targets, h)) for s, h in HASH.items()}

    def source(self, start, stop):
        hash_of = lambda script: HASH.get(bytes(script))  # noqa: E731
        for h in range(start, stop + 1):
            yield self.m.block_hits(h, BLOCKS[h], [tx.spent for tx in BLOCKS[h]], hash_of, self.targets)

    def inputs(self):
        r = self.row
        # Two graphs: g1 ends at block 3 (nodes B, C, D, a tx node, the target), g2 at block 7 (A, B, C, E, F).
        nodes = self.m.NodeIndex(["g1", "g2"], [0, 5, 10],
                                 [r[b"B"], r[b"C"], -1, r[b"D"], -1, r[b"A"], r[b"B"], r[b"C"], r[b"E"], r[b"F"]])
        sender, receiver, co_output = 0, 1, 3
        rows = self.m.CounterpartyRows(
            ["g2", "g1"], [0, 4, 7],  # another graph order than the node index
            [r[b"A"], r[b"B"], r[b"E"], r[b"F"], r[b"B"], r[b"C"], r[b"D"]],
            [sender, receiver, receiver, co_output, sender, sender, receiver],
            [5.0, 1.0, 2.0, 3.0, 4.0, 4.0, 1.5])
        heights = {"g1": (3.0, 0), "g2": (7.0, 0)}
        return nodes, rows, heights

    def run_full(self, checkpoint_at=None):
        nodes, rows, heights = self.inputs()
        exact = self.m.ExactPass(len(self.targets), nodes, rows, heights, end=END)
        if checkpoint_at is None:
            self.m.run_pass(exact, self.source)
            return exact
        for result in self.source(0, checkpoint_at):
            exact.apply(result)
        state = {k: np.array(v, copy=True) for k, v in exact.state().items()}
        resumed = self.m.ExactPass(len(self.targets), *self.inputs(), end=END)
        resumed.load_state(state)
        self.m.run_pass(resumed, self.source)
        return resumed

    def test_block_hits_count_once_per_transaction(self):
        h, any_idx, any_count, recv_idx, recv_count = self.m.block_hits(
            4, BLOCKS[4], [tx.spent for tx in BLOCKS[4]], lambda s: HASH.get(bytes(s)), self.targets)
        got = dict(zip(any_idx.tolist(), any_count.tolist()))
        self.assertEqual(got, {self.row[b"D"]: 1, self.row[b"E"]: 1})  # D twice in one tx -> once
        self.assertEqual(dict(zip(recv_idx.tolist(), recv_count.tolist())), {self.row[b"E"]: 1})

    def test_counters_and_node_table_match_brute_force(self):
        exact = self.run_full()
        c = exact.counters
        tip = brute_force(END)
        for s, row in tip.items():
            k = self.row[s]
            self.assertEqual((int(c.tx[k]), int(c.recv[k]), int(c.first[k]), int(c.last[k])),
                             (row["tx"], row["recv"], row["first"], row["last"]))
        self.assertEqual(int(c.tx[-1]), 0)
        # g1 at height 3, from a brute-force count up to block 3
        asof = brute_force(3)
        n = len(self.targets)
        tx, recv, first, last = (np.zeros(n, np.uint32) for _ in range(4))
        for s, row in asof.items():
            k = self.row[s]
            tx[k], recv[k], first[k], last[k] = row["tx"], row["recv"], row["first"], row["last"]
        expected = self.build.node_features(exact.nodes.index[0:5].astype(np.int64), tx, recv, first, last)
        np.testing.assert_array_equal(exact.node_out[0:5], expected.astype(np.float16))
        self.assertGreater(float(exact.node_out[0, 0]), 0)
        # g2 ends at the tip: exact == tip (build_node_chain_features with the final counters)
        tip_values = self.build.node_features(exact.nodes.index[5:10].astype(np.int64), c.tx, c.recv, c.first, c.last)
        np.testing.assert_array_equal(exact.node_out[5:10], tip_values.astype(np.float16))
        # B at height 3: 2 transactions (blocks 1, 3), receive share 0.5; at the tip 5 transactions
        b = exact.node_out[0].astype(np.float64)
        self.assertAlmostEqual(b[0], np.log1p(2), places=2)
        self.assertAlmostEqual(b[3], 0.5, places=2)
        self.assertEqual(int(exact.unseen_nodes.sum()), 0)

    def test_graph_features_v4a_v5a(self):
        exact = self.run_full()
        v4a, v5a = self.m.exact_feature_tables(exact.agg)
        g1 = exact.rows.stems.index("g1")
        asof = brute_force(3)
        # g1 senders: B (as of 3: tx 2), C (tx 2: blocks 1, 3); receiver D (tx 1)
        self.assertAlmostEqual(v5a["cd_sender_n"][g1], np.log1p(2))
        self.assertAlmostEqual(v5a["cd_sender_mean_logd"][g1], np.mean([np.log1p(asof[b"B"]["tx"]), np.log1p(asof[b"C"]["tx"])]))
        self.assertAlmostEqual(v4a["ca_sender_mean_logd"][g1], v5a["cd_sender_mean_logd"][g1])
        self.assertAlmostEqual(v4a["ca_sender_mean_logage"][g1], np.mean([np.log1p(3 - 1), np.log1p(3 - 1)]))
        recv_share_c = asof[b"C"]["recv"] / asof[b"C"]["tx"]
        self.assertAlmostEqual(v5a["cs_sender_recv_share"][g1], np.mean([asof[b"B"]["recv"] / 2, recv_share_c]))
        self.assertAlmostEqual(v5a["cs_receiver_mean_loglife"][g1], np.log(1.0))  # D: first and last block 3 as of 3
        self.assertTrue(np.isnan(v5a["cs_co_output_mean_lograte"][g1]))  # g1 has no co_output rows
        g2 = exact.rows.stems.index("g2")
        tip = brute_force(END)
        self.assertAlmostEqual(v5a["cd_receiver_service_value"][g2], 0.0)
        self.assertAlmostEqual(v5a["cs_receiver_unspent_frac"][g2],
                               np.mean([tip[s]["recv"] == tip[s]["tx"] for s in (b"B", b"E")]))

    def test_checkpoint_resume_gives_identical_outputs(self):
        full = self.run_full()
        resumed = self.run_full(checkpoint_at=4)
        np.testing.assert_array_equal(full.node_out, resumed.node_out)
        for key in full.agg:
            np.testing.assert_array_equal(full.agg[key], resumed.agg[key])

    def test_dry_run_limit_stops_early_and_answers_only_selected(self):
        nodes, rows, heights = self.inputs()
        exact = self.m.ExactPass(len(self.targets), nodes, rows, heights, end=END, limit_stems={"g1"})
        self.assertEqual(exact.stop_height(), 3)
        self.m.run_pass(exact, self.source)
        self.assertEqual(exact.next_height, 4)
        self.assertTrue(np.all(exact.node_out[5:] == 0))
        with self.assertRaises(RuntimeError):  # blocks out of order
            exact.apply((9, np.zeros(0, np.int64), np.zeros(0, np.uint32), np.zeros(0, np.int64), np.zeros(0, np.uint32)))

    def test_exact_heights(self):
        times = np.array([100, 200, 190, 300, 300, 400])  # block 2 earlier than block 1; blocks 3 and 4 share a time
        h, src = self.m.exact_heights(np.array([190.0, 300.0, 250.0, np.nan]), times)
        self.assertEqual(h[:3].tolist(), [2.0, 4.0, 2.0])
        self.assertEqual(src.tolist(), [self.m.HEIGHT_EXACT, self.m.HEIGHT_EXACT, self.m.HEIGHT_MONOTONE,
                                        self.m.HEIGHT_UNKNOWN])
        self.assertTrue(np.isnan(h[3]))

    def test_write_outputs_never_overwrite_and_load_as_node_table(self):
        exact = self.run_full()
        with tempfile.TemporaryDirectory() as tmp:
            written = self.m.write_outputs(exact, tmp)
            self.assertEqual(len(written), 5)
            with self.assertRaises(FileExistsError):
                self.m.write_outputs(exact, tmp)
            from dataset.node_chain import NodeChainStore

            store = NodeChainStore(str(Path(tmp) / "split" / "test"), ["g2", "g1"], table=str(Path(tmp) / self.m.NODE_TABLE))
            np.testing.assert_array_equal(store.rows(1).numpy(), exact.node_out[0:5].astype(np.float32))
            table = np.load(Path(tmp) / self.m.ASOF_TABLE)
            from models.tabular.features import CHAIN_ASOF, CHAIN_TABLES

            self.assertEqual(table["names"].tolist(), CHAIN_ASOF)
            self.assertEqual(table["values"].shape, (2, len(CHAIN_ASOF)))
            self.assertIn("v4a_exact", CHAIN_TABLES)
            self.assertIn("v5a_exact", CHAIN_TABLES)

    def test_export_features_matches_chain_rows_layout(self):
        from models.tabular.features import VISIBLE_V3, feature_columns

        exact = self.run_full()
        with tempfile.TemporaryDirectory() as tmp:
            out, feats = Path(tmp) / "exact", Path(tmp) / "features"
            self.m.write_outputs(exact, out)
            feats.mkdir()
            rng = np.random.default_rng(1)
            for split, names in (("train", ["g1"]), ("valid", ["g2"]), ("test", ["g2", "g1"])):
                np.savez(feats / f"v3_{split}.npz", names=np.array(names), columns=np.array(VISIBLE_V3),
                         raw_labels=np.array(["white"] * len(names)), X=rng.normal(size=(len(names), len(VISIBLE_V3))))
            written = self.m.export_features(out, feats)
            self.assertEqual(len(written), 6)
            z = np.load(feats / "v5a_exact_test.npz")
            v3 = np.load(feats / "v3_test.npz")
            self.assertEqual(z["columns"].tolist(), list(feature_columns("v5a_exact")))
            np.testing.assert_array_equal(z["X"][:, :len(VISIBLE_V3)], v3["X"])
            table = np.load(out / self.m.ACTIVITY_TABLE)
            row = table["addresses"].tolist().index("g1")
            np.testing.assert_array_equal(z["X"][1, len(VISIBLE_V3):], table["values"][row].astype(np.float64))
            self.assertEqual(z["raw_labels"].tolist(), ["white", "white"])
            with self.assertRaises(FileExistsError):
                self.m.export_features(out, feats)

    def test_make_configs_modes(self):
        mk = _load("make_configs", "data/models/paper/asof/make_configs.py")
        exact = mk.build("v12_1_exact")
        approx = mk.build("v12_1_exact", "approx")
        self.assertIn("models/ensemble/ensemble_paper_e_8_6.json", exact)
        self.assertIn("models/ensemble/ensemble_paper_e_8_4_approx.json", approx)
        self.assertNotIn("models/ensemble/ensemble_paper_e_8_6.json", approx)
        for files in (exact, approx):
            for path, content in files.items():
                for member in content.get("members", []):
                    self.assertTrue((ROOT / member["hyperparams"]).exists() or member["hyperparams"] in files, member)
        members = {m["hyperparams"] for m in approx["models/ensemble/ensemble_paper_e_8_5_approx.json"]["members"]}
        self.assertFalse(any("exact" in m for m in members))
        self.assertEqual(exact["models/tabular/hyperparams_paper_v4a_exact.json"]["meta"]["version"], "v_17_0")
        self.assertEqual(exact["models/tabular/hyperparams_paper_v5a_exact_fb.json"]["meta"]["version"], "v_17_3")


if __name__ == "__main__":
    unittest.main()

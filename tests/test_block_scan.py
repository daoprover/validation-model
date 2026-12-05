import tempfile
import unittest
from pathlib import Path

from index.block_scan import ScanState, collect_transactions
from utils.bitcoin_codec import parse_spent_outputs, script_to_address


class AddressEncodingTests(unittest.TestCase):
    def test_reference_vectors(self):
        vectors = {
            # P2PKH / P2SH (bitcoin wiki), P2WPKH / P2WSH (BIP173), P2TR (BIP350)
            "76a91477bff20c60e522dfaa3350c39b030a5d004e839a88ac": "1BvBMSEYstWetqTFn5Au4m4GFg7xJaNVN2",
            "a914b472a266d0bd89c13706a4132ccfb16f7c3b9fcb87": "3J98t1WpEZ73CNmQviecrnyiWrnqRhWNLy",
            "0014751e76e8199196d454941c45d1b3a323f1433bd6": "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4",
            "00201863143c14c5166804bd19203356da136c985678cd4d27a1b8c6329604903262":
                "bc1qrp33g0q5c5txsp9arysrx4k6zdkfs4nce4xj0gdcccefvpysxf3qccfmv3",
            "512079be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798":
                "bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqzk5jj0",
        }
        for script, address in vectors.items():
            self.assertEqual(script_to_address(bytes.fromhex(script)), address)

    def test_scripts_without_an_address(self):
        p2pk = "41" + "04" + "11" * 64 + "ac"
        op_return = "6a0568656c6c6f"
        bad_v0_length = "0010" + "00" * 16
        for script in (p2pk, op_return, bad_v0_length):
            self.assertIsNone(script_to_address(bytes.fromhex(script)))


class SpentOutputParsingTests(unittest.TestCase):
    def test_layout(self):
        # 2 txs: coinbase (no inputs), then one input spending 1000 sat to OP_TRUE.
        data = bytes.fromhex("02" + "00" + "01" + (1000).to_bytes(8, "little").hex() + "01" + "51")
        self.assertEqual(parse_spent_outputs(data), [[], [(1000, b"\x51")]])

    def test_trailing_bytes_are_rejected(self):
        with self.assertRaises(ValueError):
            parse_spent_outputs(bytes.fromhex("0100ff"))


class ScanStateTests(unittest.TestCase):
    def test_addresses_over_the_limit_are_dropped_for_good(self):
        with tempfile.TemporaryDirectory() as directory:
            state = ScanState(params={}, shard_dir=directory, shard_count=4)
            state.open()
            for index in range(4):
                state.add(b"a", {"hash": f"tx-{index}"}, max_transactions=3)
            state.add(b"a", {"hash": "late"}, max_transactions=3)
            state.add(b"b", {"hash": "tx-b"}, max_transactions=3)
            state.add(b"c", None, max_transactions=3)  # worker-side overflow report
            state.save(str(Path(directory) / "checkpoint.pkl"))
            state.close()
            grouped = {}
            for shard in collect_transactions(state, max_transactions=3):
                grouped.update(shard)

        self.assertTrue(state.over_limit(b"a", 3))
        self.assertEqual(grouped, {b"b": [{"hash": "tx-b"}]})

    def test_resume_truncates_records_written_after_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = str(Path(directory) / "checkpoint.pkl")
            state = ScanState(params={"p": 1}, shard_dir=directory, shard_count=2)
            state.open()
            state.add(b"a", {"hash": "kept"}, max_transactions=None)
            state.save(checkpoint)
            state.add(b"a", {"hash": "lost-in-crash"}, max_transactions=None)
            state._handles[state.shard_of(b"a")].flush()
            state.close()

            resumed = ScanState.load(checkpoint, {"p": 1})
            resumed.open()
            resumed.close()
            records = list(resumed.read_shard(resumed.shard_of(b"a")))

        self.assertEqual(records, [(b"a", {"hash": "kept"})])


class WriteGraphsTests(unittest.TestCase):
    @staticmethod
    def _tx(txid, sender, receiver, when):
        return {"hash": txid, "time": when, "fee": 100, "size": 250,
                "inputs": [{"prev_out": {"addr": sender, "value": 5000}}],
                "out": [{"addr": receiver, "value": 4900, "n": 0}]}

    def test_streamed_writer_matches_in_memory_graphs_and_skips_existing(self):
        import logging

        import networkx as nx

        from index.block_scan import write_graphs
        from utils.graph import GraphHelper

        with tempfile.TemporaryDirectory() as directory:
            state = ScanState(params={}, shard_dir=Path(directory) / "shards", shard_count=2)
            state.open()
            txs = {
                b"a": [self._tx("t1", "A", "X", 100), self._tx("t2", "Y", "A", 200)],
                b"b": [self._tx("t3", "B", "Z", 300)],
                b"c": [self._tx("t4", "C", "Z", 400)],
            }
            for script, items in txs.items():
                for tx in items:
                    state.add(script, tx, max_transactions=1000)
            state.save(str(Path(directory) / "checkpoint.pkl"))
            state.close()
            labeled = {b"a": ("A", "anomaly"), b"b": ("B", "white"), b"c": ("C", "white")}
            helper = GraphHelper(logging.getLogger("test"))
            # large_bytes=0 sends every address through the deferred large-graph pool.
            for large_bytes in (1 << 20, 0):
                with self.subTest(large_bytes=large_bytes):
                    output = Path(directory) / f"graphs-{large_bytes}"
                    output.mkdir()
                    (output / "C.gexf").write_text("existing")  # must not be overwritten
                    counts = write_graphs(str(output), labeled, state, 1000, 2, logging.getLogger("test"),
                                          large_bytes=large_bytes)
                    for script, (address, label) in [(b"a", ("A", "anomaly")), (b"b", ("B", "white"))]:
                        written = nx.read_gexf(output / f"{address}.gexf")
                        expected = helper.build_transaction_graph(txs[script])
                        self.assertEqual(written.graph["name"], label)
                        self.assertEqual(set(written.nodes), {str(node) for node in expected.nodes})
                        self.assertEqual(written.number_of_edges(), expected.number_of_edges())
                    self.assertEqual((output / "C.gexf").read_text(), "existing")
                    self.assertEqual(list(output.glob("*.tmp")), [])
                    self.assertEqual(counts["written"], 2)
                    self.assertEqual(counts["existing"], 1)


    def test_small_graphs_are_spread_over_extra_directories_without_duplicates(self):
        import logging

        from index.block_scan import write_graphs

        with tempfile.TemporaryDirectory() as directory:
            state = ScanState(params={}, shard_dir=Path(directory) / "shards", shard_count=1)
            state.open()
            labeled = {}
            for index in range(6):
                script = f"s{index}".encode()
                labeled[script] = (f"A{index}", "white")
                state.add(script, self._tx(f"t{index}", f"A{index}", "X", index + 1), max_transactions=1000)
            state.save(str(Path(directory) / "checkpoint.pkl"))
            state.close()
            hdd, ssd, full = (Path(directory) / name for name in ("hdd", "ssd", "full"))
            ssd.mkdir()
            (ssd / "A0.gexf").write_text("already on the ssd")

            counts = write_graphs(str(hdd), labeled, state, 1000, 2, logging.getLogger("test"),
                                  extra_dirs=[(str(ssd), 0), (str(full), 1 << 62)])

            on_hdd = {p.stem for p in hdd.glob("*.gexf")}
            on_ssd = {p.stem for p in ssd.glob("*.gexf")}
            self.assertEqual(on_hdd & on_ssd, set())
            self.assertEqual(on_hdd | on_ssd, {f"A{index}" for index in range(6)})
            self.assertTrue(on_hdd and len(on_ssd) > 1)
            self.assertEqual(list(full.glob("*.gexf")), [])  # no room above its reserve
            self.assertEqual((ssd / "A0.gexf").read_text(), "already on the ssd")
            self.assertEqual((counts["written"], counts["existing"]), (5, 1))

    def test_capped_addresses_keep_their_first_transactions(self):
        import logging

        import networkx as nx

        from index.block_scan import write_graphs

        with tempfile.TemporaryDirectory() as directory:
            state = ScanState(params={}, shard_dir=Path(directory) / "shards", shard_count=1)
            state.open()
            for index in range(4):  # both addresses have 4 transactions, the limit is 2
                for script, address in ((b"busy", "B"), (b"other", "O")):
                    state.add(script, self._tx(f"{address}{index}", address, "X", index + 1), max_transactions=2)
            state.save(str(Path(directory) / "checkpoint.pkl"))
            state.close()
            labeled = {b"busy": ("B", "anomaly"), b"other": ("O", "white")}
            output = Path(directory) / "graphs"
            counts = write_graphs(str(output), labeled, state, 2, 1, logging.getLogger("test"),
                                  capped=frozenset({b"busy"}))
            self.assertEqual({p.stem for p in output.glob("*.gexf")}, {"B"})
            transactions = {node for node in nx.read_gexf(output / "B.gexf").nodes if node.startswith("transaction:")}
            self.assertEqual(transactions, {"transaction:B0", "transaction:B1"})
            self.assertEqual((counts["written"], counts["capped"], counts["over_limit"]), (1, 1, 1))

if __name__ == "__main__":
    unittest.main()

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


if __name__ == "__main__":
    unittest.main()

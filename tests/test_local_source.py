import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

from index.index import Indexer
from index.local_source import LocalNodeSource, to_blockchain_info_tx


def core_tx(txid, block_time=1_500_000_000, coinbase=False):
    """A Bitcoin Core ``getrawtransaction <txid> 2`` result."""
    vin = (
        [{"coinbase": "03abcdef"}]
        if coinbase
        else [
            {"txid": "prev", "vout": 1, "prevout": {
                "value": Decimal("0.1"), "scriptPubKey": {"address": "sender"}}},
            {"txid": "prev", "vout": 2, "prevout": {
                "value": Decimal("0.2"), "scriptPubKey": {"type": "nonstandard"}}},
        ]
    )
    return {
        "txid": txid,
        "size": 226,
        "blocktime": block_time,
        "fee": Decimal("0.00001"),
        "vin": vin,
        "vout": [
            {"n": 0, "value": Decimal("0.29999"), "scriptPubKey": {"address": "receiver"}},
        ],
    }


class FakeRPC:
    def __init__(self, histories=None):
        self.histories = histories or {}

    def call(self, method, *params):
        if method == "validateaddress":
            address = params[0]
            return {"isvalid": address != "bad", "scriptPubKey": address.encode().hex()}
        if method == "getblock":
            return {"tx": ["coinbase-tx", "tx-a", "tx-b"]}
        raise AssertionError(method)

    def batch(self, calls):
        results = []
        for method, params in calls:
            if method == "getblockhash":
                results.append(f"hash-{params[0]}")
            elif method == "getrawtransaction":
                results.append(core_tx(params[0]))
            else:
                raise AssertionError(method)
        return results


class FakeElectrs:
    def __init__(self, histories):
        self.histories = histories

    def call(self, method, *params):
        assert method == "blockchain.scripthash.get_history"
        for address, history in self.histories.items():
            from utils.node_client import script_hash

            if script_hash(address.encode().hex()) == params[0]:
                return history
        return []


def make_source(histories):
    source = LocalNodeSource.__new__(LocalNodeSource)
    source.logger = Mock()
    source.rpc = FakeRPC()
    source.electrs = FakeElectrs(histories)
    source.rpc_batch_size = 2
    source.white_txs_per_block = 16
    source._block_hashes = {}
    import threading

    source._block_hash_lock = threading.Lock()
    return source


class ConversionTests(unittest.TestCase):
    def test_core_tx_is_converted_to_exact_satoshis(self):
        tx = to_blockchain_info_tx(core_tx("tx-1"))
        self.assertEqual(tx["hash"], "tx-1")
        self.assertEqual(tx["fee"], 1000)
        self.assertEqual(tx["time"], 1_500_000_000)
        self.assertEqual(tx["inputs"][0]["prev_out"], {"addr": "sender", "value": 10_000_000, "n": 1})
        # Inputs without an address keep their value but have no addr.
        self.assertIsNone(tx["inputs"][1]["prev_out"]["addr"])
        self.assertEqual(tx["out"][0]["value"], 29_999_000)

    def test_coinbase_input_matches_graph_helper_coinbase_check(self):
        from utils.graph import GraphHelper

        tx = to_blockchain_info_tx(core_tx("cb", coinbase=True))
        self.assertTrue(GraphHelper.is_coinbase(tx))


class LocalSourceTests(unittest.TestCase):
    def test_history_skips_unconfirmed_and_batches_lookups(self):
        source = make_source({"addr": [
            {"tx_hash": "tx-1", "height": 10},
            {"tx_hash": "tx-2", "height": 11},
            {"tx_hash": "tx-3", "height": 12},
            {"tx_hash": "mempool", "height": 0},
        ]})
        transactions = source.get_transactions("addr")
        self.assertEqual([tx["hash"] for tx in transactions], ["tx-1", "tx-2", "tx-3"])

    def test_history_over_limit_and_invalid_addresses_return_nothing(self):
        source = make_source({"addr": [{"tx_hash": f"tx-{i}", "height": i + 1} for i in range(5)]})
        self.assertEqual(source.get_transactions("addr", max_transactions=4), [])
        self.assertEqual(source.get_transactions("bad"), [])

    def test_white_addresses_never_include_the_coinbase(self):
        source = make_source({})
        addresses = source.get_white_addresses(400000)
        self.assertEqual(addresses, ["sender", "receiver"])


class ParallelIndexerTests(unittest.TestCase):
    def test_parallel_workers_write_one_graph_per_address(self):
        histories = {
            f"addr-{i}": [{"tx_hash": f"tx-{i}", "height": i + 1}] for i in range(12)
        }
        source = make_source(histories)
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "labels.csv"
            rows = "".join(f"addr-{i},ransomware\n" for i in range(12))
            csv_path.write_text("address,label\n" + rows, encoding="utf-8")
            graphs = Path(directory) / "graphs"

            Indexer(Mock(), sleep_time=0, source=source, workers=4).index_black_addresses(
                graphs, csv_path
            )

            self.assertEqual(len(list(graphs.glob("*.gexf"))), 12)

    def test_indexer_aborts_when_the_backend_is_down(self):
        class DeadSource:
            def get_transactions(self, *args, **kwargs):
                return []

        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "labels.csv"
            rows = "".join(f"addr-{i},ransomware\n" for i in range(Indexer.MAX_CONSECUTIVE_FAILURES + 5))
            csv_path.write_text("address,label\n" + rows, encoding="utf-8")
            indexer = Indexer(Mock(), sleep_time=0, source=DeadSource(), workers=4)
            with self.assertRaisesRegex(RuntimeError, "in a row"):
                indexer.index_black_addresses(Path(directory) / "graphs", csv_path)


if __name__ == "__main__":
    unittest.main()

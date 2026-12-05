import json
import logging
import os
import pickle
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from index.validate_topup import main
from utils.graph import GraphHelper

# Format-only addresses; scripts are arbitrary distinct bytes.
ANOMALY, WHITE, EMPTY, BUSY = ("1" + c * 30 for c in "ABCD")
SCRIPTS = {address: bytes([n]) * 22 for n, address in enumerate((ANOMALY, WHITE, EMPTY, BUSY), 1)}


def _tx(txid, target, time, receive=True):
    other = "1" + "Z" * 30
    sender, receiver = (other, target) if receive else (target, other)
    return {"hash": txid, "time": time, "fee": 100, "size": 200,
            "inputs": [{"prev_out": {"addr": sender, "value": 1000}}], "out": [{"addr": receiver, "value": 900}]}


def _build(root, break_things=False):
    graphs, topup = root / "graphs", root / "topup"
    graphs.mkdir()
    topup.mkdir()
    labels = {ANOMALY: "wybSextortionScam", WHITE: "white", EMPTY: "wybSextortionScam", BUSY: "white"}
    counts = {SCRIPTS[ANOMALY]: 2, SCRIPTS[WHITE]: 1, SCRIPTS[BUSY]: 5}
    (topup / "targets.json").write_text(json.dumps({"end_block": 99, "targets": [
        [SCRIPTS[a].hex(), a, label] for a, label in labels.items()]}))
    with open(topup / "count_checkpoint.pkl", "wb") as handle:
        pickle.dump({"params": {"start_block": 0, "end_block": 99, "chunk_size": 25}, "next_chunk": 4,
                     "counts": counts}, handle)
    (topup / "manifest.json").write_text(json.dumps({
        "addresses_over_limit": 1, "graphs": {"written": 2, "existing": 0, "no_transactions": 1, "over_limit": 1}}))
    helper = GraphHelper(logging.getLogger(__name__))
    histories = {ANOMALY: [_tx("aa" * 32, ANOMALY, 1000), _tx("bb" * 32, ANOMALY, 2000, receive=False)],
                 WHITE: [_tx("cc" * 32, WHITE, 1500)]}
    for address, txs in histories.items():
        label = "white" if (break_things and address == ANOMALY) else labels[address]
        if break_things and address == WHITE:
            continue  # missing graph
        helper.save_transaction_graph_to_gexf(helper.build_transaction_graph(txs), str(graphs / f"{address}.gexf"), label)
    if break_things:
        (graphs / f"{EMPTY}.gexf.tmp").write_text("partial")
    (root / "heist.csv").write_text("address,label\n")
    (root / "extra.json").write_text(json.dumps({"labels": [
        {"address": a, "label": labels[a], "source": "wyb", "category": "extortion"} for a in (ANOMALY, EMPTY)]}))
    (root / "whites.json").write_text(json.dumps({"labels": [
        {"address": WHITE, "label": "white", "source": "realcats", "white_category": "exchange_customer"}]}))
    config = {"dataset": {
        "raw_dataset": str(graphs), "raw_dataset_csv": str(root / "heist.csv"), "max_transactions_per_address": 3,
        "extra_labels": [{"path": str(root / "extra.json"), "format": "labels_json"}],
        "extra_white_labels": [{"path": str(root / "whites.json")}],
        "node": {"bitcoind_url": "http://127.0.0.1:9", "electrs_address": "127.0.0.1:9", "timeout": 1},
        "scan": {"topup_checkpoint_dir": str(topup), "extra_output_dirs": []}}}
    (root / "hyperparams.json").write_text(json.dumps(config))
    return root / "hyperparams.json"


# What electrs lists per address (txids up to the end block); BUSY's history is "too large".
HISTORIES = {ANOMALY: ["aa" * 32, "bb" * 32], WHITE: ["cc" * 32], EMPTY: [], BUSY: None}


class FakeElectrs:
    def __init__(self, histories):
        from utils.node_client import script_hash

        self.by_hash = {script_hash(SCRIPTS[a].hex()): h for a, h in histories.items()}

    def call(self, method, *params):
        from utils.node_client import NodeError

        if method == "blockchain.headers.subscribe":
            return {"height": 120}
        history = self.by_hash[params[0]]
        if history is None:
            raise NodeError("history too large")
        return [{"tx_hash": txid, "height": 50} for txid in history] + [{"tx_hash": "99" * 32, "height": 110}]


class ValidateTopupTest(unittest.TestCase):
    def _run(self, break_things, electrs=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hyperparams = _build(root, break_things)
            out = root / "report.json"
            args = ["--hyperparams", str(hyperparams), "--workers", "1", "--out", str(out)]
            if electrs is None:
                code = main(args + ["--skip-electrs"])
            else:
                with mock.patch("utils.node_client.ElectrsClient", lambda *a: FakeElectrs(electrs)):
                    code = main(args)
            return code, json.loads(out.read_text())

    def test_electrs_agrees(self):
        code, report = self._run(False, HISTORIES)
        self.assertEqual(code, 0, report["summary"])
        self.assertEqual([c["name"] for c in report["layers"]["3_electrs"] if c["ok"]],
                         ["written_graph_equals_electrs_history", "no_transactions_really_empty",
                          "over_limit_really_over"])

    def test_electrs_disagrees(self):
        histories = {**HISTORIES, WHITE: ["cc" * 32, "dd" * 32], EMPTY: ["ee" * 32], BUSY: ["ff" * 32]}
        code, report = self._run(False, histories)
        self.assertEqual(code, 1)
        self.assertEqual(set(report["summary"]["failed"]), {
            "written_graph_equals_electrs_history", "no_transactions_really_empty", "over_limit_really_over"})

    def test_clean_run_passes(self):
        code, report = self._run(False)
        self.assertEqual(code, 0, report["summary"])
        self.assertEqual(report["breakdown_by_source"]["written"],
                         {"anomaly/wyb/extortion": 1, "white/realcats/exchange_customer": 1})
        self.assertEqual(report["breakdown_by_source"]["no_transactions"], {"anomaly/wyb/extortion": 1})
        self.assertIn("electrs", report["summary"]["skipped"])

    def test_broken_run_fails(self):
        code, report = self._run(True)
        self.assertEqual(code, 1)
        failed = set(report["summary"]["failed"])
        self.assertTrue({"every_eligible_has_graph", "no_tmp_files_left", "graph_label"} <= failed, failed)


def _coinbase(txid, receiver, time):
    return {"hash": txid, "time": time, "fee": 0, "size": 150, "inputs": [{}], "out": [{"addr": receiver, "value": 625000000}]}


class IntegerDeclaredFloatTest(unittest.TestCase):
    """A coinbase first in the file used to make write_gexf declare total_received as ``long``."""

    def _legacy_file(self, root):
        # The layout older graphs have: an integer first value, floats after it.
        import networkx as nx

        graph = nx.DiGraph(name="white")
        graph.add_node("transaction:" + "aa" * 32, node_type=1, total_received=0, last_transaction_time=1000.0)
        graph.add_node(f"address:{WHITE}", node_type=0, total_received=2500816405.0, num_transactions=1.0)
        graph.add_edge("transaction:" + "aa" * 32, f"address:{WHITE}", amount=2500816405.0)
        path = root / "legacy.gexf"
        nx.write_gexf(graph, path)
        self.assertIn('title="total_received" type="long"', path.read_text())
        return path

    def test_builder_writes_float_totals_for_coinbase(self):
        import networkx as nx

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "g.gexf"
            helper = GraphHelper(logging.getLogger(__name__))
            helper.save_transaction_graph_to_gexf(
                helper.build_transaction_graph([_coinbase("aa" * 32, WHITE, 1000), _tx("bb" * 32, WHITE, 2000)]), str(path), "white")
            self.assertNotIn('type="long"', path.read_text().split("<nodes>")[0].replace('title="node_type" type="long"', ""))
            nx.read_gexf(path)  # plain networkx reads it

    def test_tolerant_reader_and_stream_check_accept_legacy_file(self):
        import networkx as nx
        from index.validate_topup import check_graph
        from utils.graph import read_gexf

        with tempfile.TemporaryDirectory() as directory:
            path = self._legacy_file(Path(directory))
            with self.assertRaises(ValueError):
                nx.read_gexf(path)
            graph = read_gexf(path)
            self.assertEqual(graph.nodes[f"address:{WHITE}"]["total_received"], 2500816405.0)
            self.assertEqual(GraphHelper().load_transaction_graph_from_gexf(str(path))[1], "white")
            problems, txids = check_graph((str(path), WHITE, "white", 1, None))
            self.assertEqual((problems, txids), ([], ["aa" * 32]))

    def test_stream_check_rejects_non_numbers(self):
        from index.validate_topup import check_graph

        with tempfile.TemporaryDirectory() as directory:
            path = self._legacy_file(Path(directory))
            path.write_text(path.read_text().replace('value="2500816405.0"', 'value="lots"', 1))
            problems, txids = check_graph((str(path), WHITE, "white", 1, None))
            self.assertEqual([name for name, _ in problems], ["parses"])
            self.assertIsNone(txids)


if __name__ == "__main__":
    unittest.main()

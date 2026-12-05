import importlib.util
import logging
import tempfile
import unittest
from pathlib import Path

import numpy as np

from utils.graph import GraphHelper

_SPEC = importlib.util.spec_from_file_location("extract_counterparties",
                                               Path(__file__).parent.parent / "data/models/v7/extract_counterparties.py")
cp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cp)


def _tx(txid, inputs, outputs, when=100):
    return {"hash": txid, "time": when, "fee": 10, "size": 200,
            "inputs": [{"prev_out": {"addr": a, "value": v}} for a, v in inputs],
            "out": [{"addr": a, "value": v, "n": i} for i, (a, v) in enumerate(outputs)]}


class CounterpartyRolesTest(unittest.TestCase):
    def test_roles_amounts_and_pruning(self):
        txs = [_tx("t1", [("S1", 500), ("S2", 300)], [("A", 700), ("X", 90)]),   # A receives
               _tx("t2", [("A", 700), ("C", 100)], [("R", 750), ("A", 40)]),     # A spends, change to itself
               _tx("t3", [("S1", 200)], [("A", 190)])]                           # pruned below
        helper = GraphHelper(logging.getLogger("test"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "A.gexf"
            helper.save_transaction_graph_to_gexf(helper.build_transaction_graph(txs), str(path), label="white")
            cp._PRUNE = {"A": {cp.transaction_key("transaction:t3")}}
            stem, kept, pruned, hashes, roles, amounts, ntx = cp.counterparties(str(path))
            cp._PRUNE = {}
        rows = {(h, int(r)): (a, int(n)) for h, r, a, n in zip(hashes.tolist(), roles, amounts, ntx)}
        h = cp.address_hash
        self.assertEqual((stem, kept, pruned), ("A", 2, 1))
        self.assertEqual(rows[(h("S1"), cp.SENDER)], (500.0, 1))
        self.assertEqual(rows[(h("S2"), cp.SENDER)], (300.0, 1))
        self.assertEqual(rows[(h("X"), cp.CO_OUTPUT)], (90.0, 1))
        self.assertEqual(rows[(h("R"), cp.RECEIVER)], (750.0, 1))
        self.assertEqual(rows[(h("C"), cp.CO_INPUT)], (100.0, 1))
        self.assertNotIn(h("A"), {k[0] for k in rows})
        self.assertEqual(len(rows), 5)
        self.assertEqual(hashes.dtype, np.uint64)


if __name__ == "__main__":
    unittest.main()

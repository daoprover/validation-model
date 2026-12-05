import unittest

from index.provider_whites import PAGE_SIZE, address_history


def _tx(txid, height):
    return {"txid": txid, "status": {"block_height": height, "block_time": 1_600_000_000 + height},
            "fee": 100, "size": 200,
            "vin": [{"prevout": {"scriptpubkey_address": "S", "value": 1000}}],
            "vout": [{"scriptpubkey_address": "A", "value": 900}]}


class FakeClient:
    """Esplora-like: newest first, PAGE_SIZE per page, paged by last txid."""

    def __init__(self, heights):
        self.txs = [_tx(f"t{index}", height) for index, height in enumerate(sorted(heights, reverse=True))]
        self.calls = 0

    def get(self, path):
        self.calls += 1
        if path.count("/") == 2:
            return {"chain_stats": {"tx_count": len(self.txs)}}
        parts = path.split("/txs/chain")
        start = 0
        if parts[1]:
            last = parts[1].strip("/")
            start = next(i for i, tx in enumerate(self.txs) if tx["txid"] == last) + 1
        return self.txs[start:start + PAGE_SIZE]


class AddressHistoryTests(unittest.TestCase):
    def test_cuts_at_end_height_and_pages(self):
        client = FakeClient(list(range(100, 160)))  # 60 txs at heights 100..159
        txs, reason = address_history(client, "A", end_height=129, max_transactions=1000)
        self.assertIsNone(reason)
        self.assertEqual(len(txs), 30)
        self.assertTrue(all(tx["time"] <= 1_600_000_000 + 129 for tx in txs))
        self.assertEqual(txs[0]["inputs"][0]["prev_out"], {"addr": "S", "value": 1000})

    def test_limit_counts_only_transactions_up_to_end_height(self):
        heights = list(range(0, 40)) + list(range(1000, 1100))  # 40 in range, 100 after the end
        txs, reason = address_history(FakeClient(heights), "A", end_height=500, max_transactions=50)
        self.assertIsNone(reason)
        self.assertEqual(len(txs), 40)
        _, reason = address_history(FakeClient(heights), "A", end_height=500, max_transactions=39)
        self.assertEqual(reason, "over_limit")

    def test_coinbase_input_is_marked(self):
        client = FakeClient([5])
        client.txs[0]["vin"] = [{"is_coinbase": True}]
        txs, _ = address_history(client, "A", end_height=10, max_transactions=10)
        self.assertEqual(txs[0]["inputs"], [{"prev_out": {"n": 0xFFFFFFFF, "value": 0}}])


if __name__ == "__main__":
    unittest.main()

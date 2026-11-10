"""Transaction source backed by a local bitcoind + electrs instead of blockchain.info.

electrs answers "which transactions touch this address" and bitcoind returns
each transaction with its fee and spent outputs (``getrawtransaction`` with
verbosity 2 and the block hash, so no ``txindex`` is needed). Results are
converted to the blockchain.info ``rawaddr`` layout so the graph builder and
the stored GEXF features are identical for both sources.
"""

import logging
import random
import threading
from decimal import Decimal

from utils.node_client import BitcoindRPC, ElectrsClient, NodeError, load_rpc_auth, script_hash

SATOSHIS_PER_BTC = Decimal(100_000_000)
COINBASE_OUTPOINT_INDEX = 0xFFFFFFFF


def _satoshis(btc):
    return int((Decimal(btc) * SATOSHIS_PER_BTC).to_integral_value())


def _address(script_pub_key):
    # Non-standard scripts and bare P2PK outputs have no address. They are
    # skipped exactly like blockchain.info entries without ``addr``.
    return (script_pub_key or {}).get("address")


def to_blockchain_info_tx(tx):
    """Convert a Bitcoin Core verbose (verbosity 2) transaction to rawaddr layout."""
    inputs = []
    for vin in tx.get("vin", []):
        if "coinbase" in vin:
            inputs.append({"prev_out": {"n": COINBASE_OUTPOINT_INDEX, "value": 0}})
            continue
        prevout = vin.get("prevout") or {}
        inputs.append({
            "prev_out": {
                "addr": _address(prevout.get("scriptPubKey")),
                "value": _satoshis(prevout.get("value", 0)),
                "n": vin.get("vout"),
            }
        })
    outputs = [
        {
            "addr": _address(vout.get("scriptPubKey")),
            "value": _satoshis(vout.get("value", 0)),
            "n": vout.get("n"),
        }
        for vout in tx.get("vout", [])
    ]
    return {
        "hash": tx["txid"],
        "time": int(tx.get("blocktime") or tx.get("time") or 0),
        "fee": _satoshis(tx.get("fee", 0)),
        "size": int(tx.get("size", 0)),
        "inputs": inputs,
        "out": outputs,
    }


class LocalNodeSource:
    """Thread-safe source of address histories and block addresses."""

    def __init__(
        self,
        bitcoind_url="http://127.0.0.1:8332",
        electrs_address="127.0.0.1:50001",
        bitcoin_conf=None,
        datadir=None,
        rpc_batch_size=200,
        timeout=120,
        white_txs_per_block=16,
        logger=None,
    ):
        self.logger = logger or logging.getLogger(__name__)
        self.rpc = BitcoindRPC(bitcoind_url, load_rpc_auth(bitcoin_conf, datadir), timeout)
        host, _, port = electrs_address.rpartition(":")
        self.electrs = ElectrsClient(host or "127.0.0.1", int(port), timeout)
        self.rpc_batch_size = rpc_batch_size
        self.white_txs_per_block = white_txs_per_block
        self._block_hashes = {}
        self._block_hash_lock = threading.Lock()

    def check(self):
        """Fail fast with a clear message if either service is unreachable."""
        chain = self.rpc.call("getblockchaininfo")
        if chain.get("pruned"):
            raise NodeError("bitcoind is pruned; spent-output data for old blocks is missing")
        tip = self.electrs.call("blockchain.headers.subscribe")["height"]
        if tip < chain["blocks"] - 6:
            raise NodeError(f"electrs is behind bitcoind ({tip} < {chain['blocks']}); wait for it to sync")
        return {"bitcoind_height": chain["blocks"], "electrs_height": tip}

    def block_hashes(self, heights):
        missing = sorted({height for height in heights if height not in self._block_hashes})
        if missing:
            hashes = self.rpc.batch([("getblockhash", [height]) for height in missing])
            with self._block_hash_lock:
                self._block_hashes.update(zip(missing, hashes))
        return [self._block_hashes[height] for height in heights]

    def _fetch_transactions(self, txids_with_block_hash):
        transactions = []
        for start in range(0, len(txids_with_block_hash), self.rpc_batch_size):
            chunk = txids_with_block_hash[start:start + self.rpc_batch_size]
            transactions.extend(self.rpc.batch([
                ("getrawtransaction", [txid, 2, block_hash]) for txid, block_hash in chunk
            ]))
        return transactions

    def get_transactions(self, address, max_transactions=None, page_sleep=0.0):
        """Confirmed history of ``address`` in blockchain.info layout.

        Returns ``[]`` for invalid addresses, lookup errors, and histories over
        ``max_transactions`` (same contract as ``GraphHelper.get_transactions``).
        """
        try:
            info = self.rpc.call("validateaddress", address)
            if not info.get("isvalid"):
                self.logger.warning("Skipping invalid address %s", address)
                return []
            history = self.electrs.call(
                "blockchain.scripthash.get_history", script_hash(info["scriptPubKey"])
            )
            # Unconfirmed entries have height <= 0 and no block to fetch from.
            confirmed = [item for item in history if item["height"] > 0]
            if max_transactions is not None and len(confirmed) > max_transactions:
                self.logger.warning(
                    "Skipping %s: %s transactions exceeds max_transactions=%s",
                    address, len(confirmed), max_transactions,
                )
                return []
            hashes = self.block_hashes([item["height"] for item in confirmed])
            raw = self._fetch_transactions(
                [(item["tx_hash"], block_hash) for item, block_hash in zip(confirmed, hashes)]
            )
        except (NodeError, OSError, ValueError, KeyError) as exc:
            self.logger.error("Error fetching transactions for %s: %s", address, exc)
            return []
        return [to_blockchain_info_tx(tx) for tx in raw]

    def get_white_addresses(self, block_id):
        """Addresses from a seeded random sample of non-coinbase transactions.

        Fetching only ``white_txs_per_block`` transactions instead of the whole
        block keeps this to three small RPC round trips per block.
        """
        try:
            (block_hash,) = self.block_hashes([block_id])
            txids = self.rpc.call("getblock", block_hash, 1)["tx"][1:]  # [0] is coinbase
        except (NodeError, OSError) as exc:
            self.logger.error("Error fetching block %s: %s", block_id, exc)
            return []
        rng = random.Random(f"white-txs:{block_id}")
        sample = rng.sample(txids, min(self.white_txs_per_block, len(txids)))
        try:
            transactions = self._fetch_transactions([(txid, block_hash) for txid in sample])
        except (NodeError, OSError) as exc:
            self.logger.error("Error fetching transactions of block %s: %s", block_id, exc)
            return []

        addresses = []
        seen = set()
        for tx in transactions:
            converted = to_blockchain_info_tx(tx)
            candidates = [tx_input["prev_out"].get("addr") for tx_input in converted["inputs"]]
            candidates.extend(output["addr"] for output in converted["out"])
            for address in candidates:
                if address and address not in seen:
                    seen.add(address)
                    addresses.append(address)
        return addresses

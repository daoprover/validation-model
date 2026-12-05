"""Extra white graphs from public Esplora providers, in parallel with a local scan.

White addresses are sampled from the local node exactly like the block-scan
builder (``sample_white_addresses``). Their histories come from Esplora APIs
(mempool.space, blockstream.info), cut at the dataset's end block, so the
local disk stays free for a running scan. Graphs are built with the same
``GraphHelper`` code; earlier validation found provider-built and scan-built
graphs identical feature for feature.
"""

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from index.block_scan import _graph_exists, _load_or_sample_whites
from index.index import WHITE_LABEL, read_labeled_addresses

PAGE_SIZE = 25
USER_AGENT = "research-dataset-builder"


class EsploraClient:
    """Rate-limited Esplora client with retries on throttling and network errors."""

    def __init__(self, base_url, requests_per_second=1.0, timeout=60, retries=6):
        self.base_url = base_url.rstrip("/")
        self.interval = 1.0 / requests_per_second
        self.timeout = timeout
        self.retries = retries
        self._lock = threading.Lock()
        self._next_time = 0.0

    def _wait_turn(self):
        with self._lock:
            now = time.monotonic()
            wait = self._next_time - now
            self._next_time = max(now, self._next_time) + self.interval
        if wait > 0:
            time.sleep(wait)

    def get(self, path):
        delay = 5.0
        for attempt in range(self.retries):
            self._wait_turn()
            request = urllib.request.Request(self.base_url + path, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.load(response)
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == self.retries - 1:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == self.retries - 1:
                    raise
            time.sleep(delay)
            delay = min(delay * 2, 120)
        raise RuntimeError("unreachable")


def esplora_to_blockchain_info(tx):
    """Convert an Esplora transaction to the blockchain.info layout ``GraphHelper`` reads."""
    if tx["vin"] and tx["vin"][0].get("is_coinbase"):
        inputs = [{"prev_out": {"n": 0xFFFFFFFF, "value": 0}}]
    else:
        inputs = [
            {"prev_out": {"addr": vin["prevout"].get("scriptpubkey_address"), "value": vin["prevout"]["value"]}}
            for vin in tx["vin"]
        ]
    return {
        "hash": tx["txid"],
        "time": tx["status"]["block_time"],
        "fee": tx.get("fee", 0),
        "size": tx["size"],
        "inputs": inputs,
        "out": [{"addr": vout.get("scriptpubkey_address"), "value": vout["value"], "n": n}
                for n, vout in enumerate(tx["vout"])],
    }


def address_history(client, address, end_height, max_transactions, max_pages=200):
    """Confirmed transactions of ``address`` up to ``end_height``.

    Returns ``(transactions, None)`` or ``(None, reason)`` when the address
    has more than ``max_transactions`` transactions up to ``end_height``.
    """
    stats = client.get(f"/address/{address}")
    total = stats["chain_stats"]["tx_count"]
    kept, after_end, last, pages = [], 0, None, 0
    while True:
        page = client.get(f"/address/{address}/txs/chain" + (f"/{last}" if last else ""))
        pages += 1
        for tx in page:
            if tx["status"]["block_height"] > end_height:
                after_end += 1
            else:
                kept.append(tx)
        # Newest first: once a page reaches end_height, every later transaction
        # has been counted and ``total - after_end`` is exact.
        if (kept or len(page) < PAGE_SIZE) and max_transactions is not None \
                and total - after_end > max_transactions:
            return None, "over_limit"
        if len(page) < PAGE_SIZE:
            break
        if pages >= max_pages:
            return None, "too_many_pages"
        last = page[-1]["txid"]
    return [esplora_to_blockchain_info(tx) for tx in kept], None


def _write_graph(directory, address, transactions):
    from utils.graph import GraphHelper

    helper = GraphHelper(logging.getLogger(__name__))
    path = os.path.join(directory, f"{address}.gexf")
    temporary = f"{path}.tmp"
    helper.save_transaction_graph_to_gexf(helper.build_transaction_graph(transactions), temporary, WHITE_LABEL)
    os.replace(temporary, path)


def provider_whites(hyperparams, logger, workers_per_provider=2):
    """Sample ``dataset.provider_whites.samples`` locally and build their graphs from providers."""
    from utils.label_sources import read_extra_labels

    dataset = hyperparams.dataset
    scan = dataset.scan
    config = dataset.provider_whites
    end_height = config["end_block"]
    max_transactions = dataset.max_transactions_per_address
    topup_dir = Path(scan.topup_checkpoint_dir)
    topup_dir.mkdir(parents=True, exist_ok=True)
    output_dirs = [dataset.raw_dataset, *scan.extra_output_dirs]
    base_url = dataset.node.bitcoind_url.rstrip("/")

    excluded = set(read_labeled_addresses(dataset.raw_dataset_csv, include_white=False, logger=logger))
    excluded |= set(read_extra_labels(dataset.extra_labels, logger))
    for path in [Path(scan.checkpoint_dir) / "white_addresses.json", *sorted(topup_dir.glob("white_*.json"))]:
        excluded |= set(json.loads(path.read_text())["addresses"])
    targets = topup_dir / "targets.json"
    if targets.exists():
        excluded |= {address for _, address, _ in json.loads(targets.read_text())["targets"]}

    whites = {}
    for sample in config["samples"]:
        params = {key: sample[key] for key in ("start_block", "end_block", "step", "txs_per_block", "seed")}
        path = topup_dir / f"provider_white_{sample['name']}.json"
        added = _load_or_sample_whites(path, params, base_url, excluded | set(whites), scan.workers, logger)
        whites.update(added)
        logger.info("Provider white sample %s: %s addresses", sample["name"], len(added))

    pending = [address for address in sorted(whites) if not _graph_exists(output_dirs, address)]
    logger.info("Provider whites: %s sampled, %s without a graph", len(whites), len(pending))
    clients = [EsploraClient(url, config.get("requests_per_second", 1.0)) for url in config["providers"]]
    reserve = int(scan.extra_reserve_gb * (1 << 30))
    counts = {"written": 0, "over_limit": 0, "too_many_pages": 0, "no_transactions": 0, "failed": 0}
    lock = threading.Lock()
    log_path = topup_dir / "provider_whites.jsonl"

    def work(index_address):
        index, address = index_address
        client = clients[index % len(clients)]
        try:
            transactions, reason = address_history(client, address, end_height, max_transactions)
        except Exception as exc:  # noqa: BLE001 - recorded and counted, the run continues
            outcome, detail = "failed", repr(exc)[:200]
        else:
            if reason:
                outcome, detail = reason, None
            elif not transactions:
                outcome, detail = "no_transactions", None
            else:
                targets_ = [d for d in scan.extra_output_dirs
                            if os.path.isdir(d) and os.statvfs(d).f_bavail * os.statvfs(d).f_frsize > reserve]
                directory = targets_[0] if targets_ else dataset.raw_dataset
                if not _graph_exists(output_dirs, address):
                    _write_graph(directory, address, transactions)
                outcome, detail = "written", len(transactions)
        with lock:
            counts[outcome] += 1
            with open(log_path, "a") as handle:
                handle.write(json.dumps({"address": address, "outcome": outcome, "detail": detail,
                                         "provider": client.base_url}) + "\n")
            done = sum(counts.values())
            if done % 100 == 0 or done == len(pending):
                logger.info("provider whites: %s/%s %s", done, len(pending), counts)

    with ThreadPoolExecutor(max_workers=max(1, workers_per_provider * len(clients))) as pool:
        list(pool.map(work, enumerate(pending)))

    manifest = {"end_block": end_height, "samples": config["samples"], "providers": config["providers"],
                "sampled": len(whites), "counts": counts,
                "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (topup_dir / "provider_whites_manifest.json").write_text(json.dumps(manifest, indent=2))
    logger.info("Provider whites done: %s", counts)
    return manifest

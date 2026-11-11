"""Build the dataset with one parallel pass over the chain via bitcoind REST.

Looking addresses up one by one (blockchain.info, electrs) costs thousands of
random disk reads per address on an HDD-backed node. This builder instead
streams every block in height order from bitcoind's REST interface
(``/rest/block`` and ``/rest/spenttxouts``, so no ``txindex`` and no electrs
are needed), keeps the transactions touching the target addresses, and writes
one GEXF graph per address.

The transactions are converted to the blockchain.info ``rawaddr`` layout, so
graphs are identical to the ones built by the other sources.

Phases:
1. white sampling: for each sampled block, the same seeded choice of
   transactions and addresses as ``LocalNodeSource.get_white_addresses`` +
   ``Indexer.index_white``;
2. scan, in two checkpointed passes over blocks ``start_block..end_block``:
   first count the transactions of every address, then store transactions
   only for addresses within ``max_transactions_per_address`` (exchanges and
   pools would otherwise write gigabytes before being dropped);
3. write: one graph per address. Existing files are never overwritten.
"""

import json
import logging
import os
import pickle
import random
import tempfile
import time
import zlib
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from index.index import WHITE_LABEL, read_labeled_addresses
from utils.bitcoin_codec import parse_block, parse_spent_outputs, script_to_address, to_blockchain_info_tx
from utils.node_client import BitcoindRPC, load_rpc_auth

# Same constants as LocalNodeSource / Indexer so white sampling is identical.
WHITE_TXS_PER_BLOCK = 16

_worker_state = {}


def _rest(base_url, path, timeout=300, attempts=5):
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(f"{base_url}/rest/{path}", timeout=timeout) as response:
                return response.read()
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)


def _block_hash(base_url, height):
    return json.loads(_rest(base_url, f"blockhashbyheight/{height}.json"))["blockhash"]


def _fetch_block(base_url, height):
    block_hash = _block_hash(base_url, height)
    block_time, transactions = parse_block(_rest(base_url, f"block/{block_hash}.bin"))
    spent = parse_spent_outputs(_rest(base_url, f"spenttxouts/{block_hash}.bin"))
    if len(spent) != len(transactions):
        raise ValueError(f"Block {height}: {len(transactions)} txs but {len(spent)} spent lists")
    return block_hash, block_time, transactions, spent


# --- phase 1: white sampling ------------------------------------------------

def _white_candidates(task):
    """Candidate addresses of one block, mirroring LocalNodeSource.get_white_addresses."""
    base_url, height = task
    _, _, transactions, spent = _fetch_block(base_url, height)
    positions = list(range(1, len(transactions)))  # [0] is the coinbase
    rng = random.Random(f"white-txs:{height}")
    # random.sample picks by position only, so sampling positions selects the
    # same transactions as sampling the txid list.
    sample = rng.sample(positions, min(WHITE_TXS_PER_BLOCK, len(positions)))
    candidates = []
    seen = set()
    for position in sample:
        scripts = [script for _, script in spent[position]]
        scripts.extend(script for _, script in transactions[position].outputs)
        for script in scripts:
            address = script_to_address(script)
            if address and address not in seen:
                seen.add(address)
                candidates.append((address, bytes(script)))
    return height, candidates


def sample_white_addresses(base_url, heights, tx_per_block, excluded_addresses, seed, workers, logger):
    """Return ``{address: script}`` chosen exactly like ``Indexer.index_white``."""
    chosen = {}
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = ((base_url, height) for height in heights)
        for done, (height, candidates) in enumerate(pool.map(_white_candidates, tasks, chunksize=8), 1):
            candidates = [item for item in candidates if item[0] not in excluded_addresses]
            rng = random.Random(f"{seed}:{height}")
            for address, script in rng.sample(candidates, min(tx_per_block, len(candidates))):
                chosen.setdefault(address, script)
            if done % 1000 == 0 or done == len(heights):
                rate = done / max(time.monotonic() - started, 1e-9)
                logger.info("white sampling: %s/%s blocks (%.0f/s), %s addresses",
                            done, len(heights), rate, len(chosen))
    return chosen


# --- phase 2: scan ----------------------------------------------------------

def _init_scan_worker(base_url, target_scripts):
    _worker_state["base_url"] = base_url
    _worker_state["targets"] = target_scripts


def _scan_range(task):
    """Return ``[(tx_dict, [target scripts])]`` for one block range.

    Each worker counts hits per address. Once its own count exceeds
    ``max_transactions`` the global count certainly does too, so the worker
    stops building transactions for that address (pools and exchanges would
    otherwise dominate the work).
    """
    heights, max_transactions = task
    base_url = _worker_state["base_url"]
    targets = _worker_state["targets"]
    local_counts = _worker_state.setdefault("counts", {})
    matches = []
    for height in heights:
        _, block_time, transactions, spent = _fetch_block(base_url, height)
        for position, tx in enumerate(transactions):
            hits = {bytes(script) for _, script in tx.outputs if script in targets}
            hits.update(bytes(script) for _, script in spent[position] if script in targets)
            if not hits:
                continue
            live = []
            for script in hits:
                local_counts[script] = local_counts.get(script, 0) + 1
                if max_transactions is None or local_counts[script] <= max_transactions:
                    live.append(script)
                else:
                    # Report the hit without the transaction so the main
                    # process still marks the address as over the limit.
                    matches.append((None, [script]))
            if live:
                tx_dict = to_blockchain_info_tx(tx, spent[position], block_time, position == 0)
                matches.append((tx_dict, sorted(live)))
    return matches


# --- phase 2a: count transactions per address -------------------------------

def _count_range(heights):
    """Hits per target script in one block range (no transaction data)."""
    base_url = _worker_state["base_url"]
    targets = _worker_state["targets"]
    counts = {}
    for height in heights:
        _, _, transactions, spent = _fetch_block(base_url, height)
        for position, tx in enumerate(transactions):
            hits = {bytes(script) for _, script in tx.outputs if script in targets}
            hits.update(bytes(script) for _, script in spent[position] if script in targets)
            for script in hits:
                counts[script] = counts.get(script, 0) + 1
    return counts


def count_transactions(base_url, target_scripts, start_block, end_block, workers, chunk_size,
                       checkpoint_path, params, logger, checkpoint_seconds=600):
    """Count confirmed transactions per address over the whole range.

    Storing transactions only for addresses known to stay within
    ``max_transactions`` keeps the second pass small: without it, every
    exchange or pool address writes its first ``max_transactions``
    transactions before it can be dropped.
    """
    heights = range(start_block, end_block + 1)
    chunks = [heights[index:index + chunk_size] for index in range(0, len(heights), chunk_size)]
    state = {"params": params, "next_chunk": 0, "counts": {}}
    if checkpoint_path and os.path.exists(checkpoint_path):
        with open(checkpoint_path, "rb") as handle:
            saved = pickle.load(handle)
        if saved["params"] != params:
            raise ValueError(f"Checkpoint {checkpoint_path} was made with different settings; move it away first")
        state = saved
        logger.info("Resuming count pass at chunk %s/%s", state["next_chunk"], len(chunks))

    def save():
        if checkpoint_path:
            temporary = f"{checkpoint_path}.tmp"
            with open(temporary, "wb") as handle:
                pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temporary, checkpoint_path)

    started = last_checkpoint = time.monotonic()
    first_chunk = state["next_chunk"]
    counts = state["counts"]
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_scan_worker, initargs=(base_url, target_scripts)
    ) as pool:
        for chunk_index, chunk_counts in enumerate(pool.map(_count_range, chunks[first_chunk:]), start=first_chunk):
            for script, count in chunk_counts.items():
                counts[script] = counts.get(script, 0) + count
            state["next_chunk"] = chunk_index + 1
            now = time.monotonic()
            if now - last_checkpoint >= checkpoint_seconds:
                save()
                last_checkpoint = now
            if state["next_chunk"] % 200 == 0 or state["next_chunk"] == len(chunks):
                rate = (state["next_chunk"] - first_chunk) * chunk_size / max(now - started, 1e-9)
                remaining = (len(chunks) - state["next_chunk"]) * chunk_size / max(rate, 1e-9)
                logger.info("count: height %s/%s (%.0f blocks/s, ~%.0f min left) | addresses seen %s",
                            chunks[chunk_index][-1], end_block, rate, remaining / 60, len(counts))
    save()
    return counts


class ScanState:
    """Scan progress: per-address counts in memory, transactions spilled to disk.

    Matched transactions are appended to ``shard_count`` files keyed by
    address, so memory stays bounded however long the histories are. A
    checkpoint stores only the counts and the byte length of every shard;
    resuming truncates the shards to those lengths, so chunks scanned after
    the checkpoint are not duplicated.
    """

    def __init__(self, params, shard_dir, shard_count=64):
        self.params = params
        self.next_chunk = 0
        self.counts = {}
        self.shard_dir = str(shard_dir)
        self.shard_count = shard_count
        self.shard_sizes = [0] * shard_count
        self._handles = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_handles"] = None
        return state

    def shard_path(self, index):
        return os.path.join(self.shard_dir, f"shard_{index:03d}.pkl")

    def shard_of(self, script):
        return zlib.crc32(script) % self.shard_count

    def open(self):
        os.makedirs(self.shard_dir, exist_ok=True)
        self._handles = []
        for index in range(self.shard_count):
            path = self.shard_path(index)
            handle = open(path, "r+b" if os.path.exists(path) else "w+b")
            handle.truncate(self.shard_sizes[index])
            handle.seek(self.shard_sizes[index])
            self._handles.append(handle)

    def close(self):
        for handle in self._handles or []:
            handle.close()
        self._handles = None

    def over_limit(self, script, max_transactions):
        return max_transactions is not None and self.counts.get(script, 0) > max_transactions

    def add(self, script, tx_dict, max_transactions):
        self.counts[script] = self.counts.get(script, 0) + 1
        if tx_dict is None or self.over_limit(script, max_transactions):
            return
        record = zlib.compress(pickle.dumps((script, tx_dict), protocol=pickle.HIGHEST_PROTOCOL), 6)
        handle = self._handles[self.shard_of(script)]
        handle.write(len(record).to_bytes(4, "little"))
        handle.write(record)

    def save(self, path):
        for index, handle in enumerate(self._handles or []):
            handle.flush()
            os.fsync(handle.fileno())
            self.shard_sizes[index] = handle.tell()
        temporary = f"{path}.tmp"
        with open(temporary, "wb") as handle:
            pickle.dump(self, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, path)

    @staticmethod
    def load(path, params):
        with open(path, "rb") as handle:
            state = pickle.load(handle)
        if state.params != params:
            raise ValueError(
                f"Checkpoint {path} was made with different settings; "
                "move it away to start a new scan"
            )
        return state

    def read_shard(self, index):
        """Yield ``(script, tx_dict)`` records of one shard."""
        with open(self.shard_path(index), "rb") as handle:
            end = self.shard_sizes[index]
            while handle.tell() < end:
                length = int.from_bytes(handle.read(4), "little")
                yield pickle.loads(zlib.decompress(handle.read(length)))


def scan_chain(base_url, target_scripts, start_block, end_block, max_transactions,
               workers, chunk_size, checkpoint_path, params, logger, checkpoint_seconds=600,
               shard_dir=None):
    heights = range(start_block, end_block + 1)
    chunks = [heights[index:index + chunk_size] for index in range(0, len(heights), chunk_size)]
    if shard_dir is None:
        shard_dir = tempfile.mkdtemp(prefix="scan_shards_")
    state = None
    if checkpoint_path and os.path.exists(checkpoint_path):
        state = ScanState.load(checkpoint_path, params)
        logger.info("Resuming scan from checkpoint at chunk %s/%s", state.next_chunk, len(chunks))
    state = state or ScanState(params, shard_dir)
    state.open()

    started = time.monotonic()
    last_checkpoint = started
    first_chunk = state.next_chunk
    try:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_scan_worker, initargs=(base_url, target_scripts)
        ) as pool:
            tasks = ((chunk, max_transactions) for chunk in chunks[first_chunk:])
            for chunk_index, matches in enumerate(pool.map(_scan_range, tasks), start=first_chunk):
                for tx_dict, scripts in matches:
                    for script in scripts:
                        state.add(script, tx_dict, max_transactions)
                state.next_chunk = chunk_index + 1
                now = time.monotonic()
                if checkpoint_path and now - last_checkpoint >= checkpoint_seconds:
                    state.save(checkpoint_path)
                    last_checkpoint = now
                if state.next_chunk % 200 == 0 or state.next_chunk == len(chunks):
                    done = state.next_chunk - first_chunk
                    rate = done * chunk_size / max(now - started, 1e-9)
                    remaining = (len(chunks) - state.next_chunk) * chunk_size / max(rate, 1e-9)
                    over = sum(1 for count in state.counts.values()
                               if max_transactions is not None and count > max_transactions)
                    logger.info(
                        "scan: height %s/%s (%.0f blocks/s, ~%.0f min left) | addresses with txs %s, over limit %s",
                        chunks[chunk_index][-1], end_block, rate, remaining / 60,
                        len(state.counts) - over, over,
                    )
        if checkpoint_path:
            state.save(checkpoint_path)
        else:
            for index, handle in enumerate(state._handles):
                handle.flush()
                state.shard_sizes[index] = handle.tell()
    finally:
        state.close()
    return state


def collect_transactions(state, max_transactions):
    """Yield ``{script: [tx_dict, ...]}`` per shard, skipping addresses over the limit."""
    for index in range(state.shard_count):
        grouped = {}
        for script, tx_dict in state.read_shard(index):
            if not state.over_limit(script, max_transactions):
                grouped.setdefault(script, []).append(tx_dict)
        yield grouped


# --- phase 3: write graphs --------------------------------------------------

def _write_graph(task):
    from utils.graph import GraphHelper

    output_dir, address, label, transactions = task
    path = os.path.join(output_dir, f"{address}.gexf")
    if os.path.exists(path):
        return "existing"
    helper = GraphHelper(logging.getLogger(__name__))
    graph = helper.build_transaction_graph(transactions)
    helper.save_transaction_graph_to_gexf(graph, path, label)
    return "written"


def write_graphs(output_dir, labeled_scripts, state, max_transactions, workers, logger, hit_counts=None):
    """Write one graph per address, shard by shard; never overwrite an existing file."""
    os.makedirs(output_dir, exist_ok=True)
    hit_counts = state.counts if hit_counts is None else hit_counts
    counts = {"written": 0, "existing": 0, "no_transactions": 0, "over_limit": 0}
    for script in labeled_scripts:
        count = hit_counts.get(script, 0)
        if max_transactions is not None and count > max_transactions:
            counts["over_limit"] += 1
        elif not count:
            counts["no_transactions"] += 1
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for shard_index, grouped in enumerate(collect_transactions(state, max_transactions), 1):
            tasks = [
                (output_dir, *labeled_scripts[script], transactions)
                for script, transactions in grouped.items()
                if script in labeled_scripts
            ]
            for outcome in pool.map(_write_graph, tasks, chunksize=16):
                counts[outcome] += 1
            logger.info("write: shard %s/%s, %s graphs written so far",
                        shard_index, state.shard_count, counts["written"])
    return counts


# --- orchestration ----------------------------------------------------------

def resolve_scripts(rpc, addresses, batch_size=1000):
    """``{address: script bytes}`` via bitcoind ``validateaddress``; invalid ones are dropped."""
    addresses = list(addresses)
    scripts = {}
    for start in range(0, len(addresses), batch_size):
        chunk = addresses[start:start + batch_size]
        results = rpc.batch([("validateaddress", [address]) for address in chunk])
        for address, info in zip(chunk, results):
            if info.get("isvalid"):
                scripts[address] = bytes.fromhex(info["scriptPubKey"])
    return scripts


def build_dataset(hyperparams, logger, workers=None, end_block=None, start_block=0):
    dataset = hyperparams.dataset
    node = dataset.node
    scan = dataset.scan
    workers = workers or scan.workers
    base_url = node.bitcoind_url.rstrip("/")
    rpc = BitcoindRPC(base_url, load_rpc_auth(node.bitcoin_conf, node.datadir), node.timeout)
    chain = rpc.call("getblockchaininfo")
    if chain.get("pruned"):
        raise RuntimeError("bitcoind is pruned; old spent outputs are unavailable")
    end_block = end_block if end_block is not None else (scan.end_block if scan.end_block is not None else chain["blocks"])
    end_block_hash = rpc.call("getblockhash", end_block)
    output_dir = dataset.raw_dataset
    checkpoint_dir = Path(scan.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    anomaly_labels = read_labeled_addresses(dataset.raw_dataset_csv, include_white=False, logger=logger)
    anomaly_scripts = resolve_scripts(rpc, anomaly_labels)
    logger.info("Anomaly addresses: %s labeled, %s valid", len(anomaly_labels), len(anomaly_scripts))

    white_path = checkpoint_dir / "white_addresses.json"
    white_params = {
        "start_block": dataset.start_block, "end_block": dataset.end_block, "step": dataset.step,
        "txs_per_block": dataset.txs_per_block, "seed": dataset.seed, "csv": str(dataset.raw_dataset_csv),
    }
    if white_path.exists():
        saved = json.loads(white_path.read_text())
        if saved["params"] != white_params:
            raise ValueError(f"{white_path} was made with different settings; move it away first")
        white = {address: bytes.fromhex(script) for address, script in saved["addresses"].items()}
        logger.info("Loaded %s white addresses from %s", len(white), white_path)
    else:
        white = sample_white_addresses(
            base_url,
            list(range(dataset.start_block, dataset.end_block, dataset.step)),
            dataset.txs_per_block,
            set(anomaly_labels),
            dataset.seed,
            workers,
            logger,
        )
        white_path.write_text(json.dumps(
            {"params": white_params, "addresses": {a: s.hex() for a, s in white.items()}}
        ))

    labeled_scripts = {script: (address, anomaly_labels[address]) for address, script in anomaly_scripts.items()}
    for address, script in white.items():
        labeled_scripts.setdefault(script, (address, WHITE_LABEL))
    target_scripts = frozenset(labeled_scripts)

    params = {
        "start_block": start_block, "end_block": end_block, "end_block_hash": end_block_hash,
        "max_transactions": dataset.max_transactions_per_address,
        "chunk_size": scan.chunk_size, "targets": len(target_scripts), "white": white_params,
    }
    max_transactions = dataset.max_transactions_per_address
    logger.info("Pass 1/2: counting transactions of %s addresses in blocks %s..%s with %s workers",
                len(target_scripts), start_block, end_block, workers)
    hit_counts = count_transactions(
        base_url, target_scripts, start_block, end_block, workers, scan.chunk_size,
        str(checkpoint_dir / "count_checkpoint.pkl"), {**params, "pass": "count"}, logger,
    )
    eligible = frozenset(
        script for script, count in hit_counts.items()
        if max_transactions is None or count <= max_transactions
    )
    logger.info("Pass 2/2: collecting transactions of %s addresses (%s over the %s-transaction limit, %s without transactions)",
                len(eligible), len(hit_counts) - len(eligible), max_transactions,
                len(target_scripts) - len(hit_counts))
    state = scan_chain(
        base_url, eligible, start_block, end_block, max_transactions,
        workers, scan.chunk_size, str(checkpoint_dir / "scan_checkpoint.pkl"),
        {**params, "pass": "collect"}, logger, shard_dir=checkpoint_dir / "shards",
    )
    counts = write_graphs(
        output_dir, labeled_scripts, state, max_transactions, workers, logger, hit_counts=hit_counts
    )
    manifest = {
        "params": params,
        "anomaly_addresses": len(anomaly_scripts),
        "white_addresses": len(white),
        "addresses_over_limit": len(hit_counts) - len(eligible),
        "graphs": counts,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (checkpoint_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    logger.info("Dataset built: %s", manifest)
    return manifest

"""Chain-wide transaction counts of every v7 counterparty, from one pass over bitcoind REST (read-only).

The v7 hub counts (graphs of our dataset a counterparty appears in) leaked labels through the
dataset's sampling design. A counterparty's activity on the whole chain does not depend on which
graphs we sampled: an exchange or a pool has a large count whatever the dataset holds.

For every block in ``start..end`` and every transaction, each address among its outputs and its
spent outputs (``/rest/spenttxouts``) is hashed like ``extract_counterparties.address_hash``.
Addresses in the counterparty set get, per transaction (deduplicated within it):
- ``tx``: transactions the address appears in (as input or output);
- ``recv``: transactions paying the address.

Output (in --out): targets.npy (sorted uint64 hashes), degree.npz (tx, recv uint32 aligned with
targets, next_chunk, params), checkpointed every few minutes so the pass resumes after a restart.
Usage: python data/models/v7/chain_degree.py [--workers 10] [--end 975359]
"""
import argparse
import hashlib
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "data/models/v7")
from index.block_scan import _fetch_block
from utils.bitcoin_codec import script_to_address

_STATE = {}
_CACHE_LIMIT = 3_000_000


def target_hashes(chunk_dir, buckets=16):
    """Sorted unique counterparty hashes over every v7 chunk."""
    per_chunk = [np.unique(np.load(p)["hash"]) for p in sorted(Path(chunk_dir).glob("*.npz"))]
    shift = np.uint64(64 - int(np.log2(buckets)))
    out = []
    for b in range(buckets):
        lo = np.uint64(b) << shift
        parts = []
        for u in per_chunk:
            i = np.searchsorted(u, lo)
            j = len(u) if b == buckets - 1 else np.searchsorted(u, np.uint64(b + 1) << shift)
            parts.append(u[i:j])
        out.append(np.unique(np.concatenate(parts)))
    return np.concatenate(out)


def _init(base_url, targets_path):
    _STATE["base_url"] = base_url
    _STATE["targets"] = np.load(targets_path, mmap_mode="r")
    _STATE["cache"] = {}


def _hash_of(script):
    """Address hash of an output script (None for scripts without an address), cached per worker."""
    cache = _STATE["cache"]
    key = bytes(script)
    value = cache.get(key, 0)
    if value != 0:
        return value
    address = script_to_address(key)
    value = None if address is None else int.from_bytes(
        hashlib.blake2b(address.encode("utf-8"), digest_size=8).digest(), "big")
    if len(cache) >= _CACHE_LIMIT:
        cache.clear()
    cache[key] = value
    return value


def _count(heights):
    """(target indices, tx counts, recv counts) over one block range."""
    base_url, targets = _STATE["base_url"], _STATE["targets"]
    any_hashes, recv_hashes = [], []
    for height in heights:
        _, _, transactions, spent = _fetch_block(base_url, height)
        for position, tx in enumerate(transactions):
            outputs = {h for h in (_hash_of(s) for _, s in tx.outputs) if h is not None}
            inputs = {h for h in (_hash_of(s) for _, s in spent[position]) if h is not None}
            recv_hashes.extend(outputs)
            any_hashes.extend(outputs | inputs)
    result = []
    for hashes in (any_hashes, recv_hashes):
        h = np.array(hashes, dtype=np.uint64)
        k = np.minimum(np.searchsorted(targets, h), len(targets) - 1)
        hit = targets[k] == h
        idx, counts = np.unique(k[hit], return_counts=True)
        result.append((idx.astype(np.int64), counts.astype(np.uint32)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", default="/mnt/mydrive/validation-model/v7_counterparties")
    parser.add_argument("--out", default="/mnt/mydrive/validation-model/v7_chain_degree")
    parser.add_argument("--rest", default="http://127.0.0.1:8332")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=975359)  # the dataset scan's end block
    parser.add_argument("--chunk", type=int, default=25)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--checkpoint-seconds", type=int, default=600)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("chain-degree")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    targets_path, state_path = out / "targets.npy", out / "degree.npz"
    if not targets_path.exists():
        targets = target_hashes(args.chunks)
        np.save(out / "targets.tmp.npy", targets)
        os.replace(out / "targets.tmp.npy", targets_path)
    targets = np.load(targets_path, mmap_mode="r")
    n = len(targets)
    logger.info("counterparty targets: %d", n)
    params = json.dumps({"start": args.start, "end": args.end, "chunk": args.chunk, "targets": n})
    heights = range(args.start, args.end + 1)
    chunks = [heights[i:i + args.chunk] for i in range(0, len(heights), args.chunk)]
    tx_count, recv_count, next_chunk = np.zeros(n, np.uint32), np.zeros(n, np.uint32), 0
    if state_path.exists():
        saved = np.load(state_path)
        if str(saved["params"]) != params:
            raise ValueError(f"{state_path} was made with different settings; move it away first")
        tx_count, recv_count, next_chunk = saved["tx"].copy(), saved["recv"].copy(), int(saved["next_chunk"])
        logger.info("resuming at chunk %d/%d", next_chunk, len(chunks))

    def save(done):
        tmp = out / "degree.tmp.npz"
        np.savez(tmp, tx=tx_count, recv=recv_count, next_chunk=done, params=params)
        os.replace(tmp, state_path)

    started = last_save = time.monotonic()
    first = next_chunk
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.rest, str(targets_path))) as pool:
        for index, ((ti, tc), (ri, rc)) in enumerate(
                pool.map(_count, chunks[first:], buffersize=args.workers * 4), start=first):
            tx_count[ti] += tc
            recv_count[ri] += rc
            now = time.monotonic()
            if now - last_save >= args.checkpoint_seconds:
                save(index + 1)
                last_save = now
            if (index + 1) % 400 == 0 or index + 1 == len(chunks):
                rate = (index + 1 - first) * args.chunk / max(now - started, 1e-9)
                left = (len(chunks) - index - 1) * args.chunk / max(rate, 1e-9)
                logger.info("height %d/%d (%.0f blocks/s, ~%.0f min left) | targets seen %d",
                            chunks[index][-1], args.end, rate, left / 60, int((tx_count > 0).sum()))
    save(len(chunks))
    logger.info("done: %d of %d targets seen, median tx %d", int((tx_count > 0).sum()), n,
                int(np.median(tx_count)))


if __name__ == "__main__":
    main()

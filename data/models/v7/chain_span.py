"""First and last block of every v7 counterparty on the chain (second read-only pass, v7c).

chain_degree.py counts activity up to block 975359, which includes activity after a graph's own
time. With the first and last height of each counterparty we can derive
- activity rate: transactions per block of its lifetime (an exchange is busy whenever it is seen);
- degree as of a graph's time, approximated as tx * (t - first) / (last - first), clipped.
Output (in --out): span.npz (first, last uint32 aligned with v7_chain_degree/targets.npy; 2**32-1 /
0 when never seen), next_chunk, params; checkpointed and resumable.
Usage: python data/models/v7/chain_span.py [--workers 10]
"""
import argparse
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
import chain_degree
from chain_degree import _hash_of, _init
from index.block_scan import _fetch_block

NEVER = np.iinfo(np.uint32).max


def _span(heights):
    """(target indices, first height, last height) over one block range."""
    base_url, targets = chain_degree._STATE["base_url"], chain_degree._STATE["targets"]
    hashes, at = [], []
    for height in heights:
        _, _, transactions, spent = _fetch_block(base_url, height)
        for position, tx in enumerate(transactions):
            seen = {h for h in (_hash_of(s) for _, s in tx.outputs) if h is not None}
            seen.update(h for h in (_hash_of(s) for _, s in spent[position]) if h is not None)
            hashes.extend(seen)
            at.extend([height] * len(seen))
    h, at = np.array(hashes, dtype=np.uint64), np.array(at, dtype=np.uint32)
    k = np.minimum(np.searchsorted(targets, h), len(targets) - 1)
    hit = targets[k] == h
    k, at = k[hit], at[hit]
    idx, first = np.unique(k, return_index=True)  # heights are appended in ascending order
    _, last_rev = np.unique(k[::-1], return_index=True)
    return idx.astype(np.int64), at[first], at[len(k) - 1 - last_rev]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--degree", default="/mnt/mydrive/validation-model/v7_chain_degree")
    parser.add_argument("--out", default="/mnt/mydrive/validation-model/v7_chain_span")
    parser.add_argument("--rest", default="http://127.0.0.1:8332")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=975359)
    parser.add_argument("--chunk", type=int, default=25)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--checkpoint-seconds", type=int, default=600)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("chain-span")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    targets_path, state_path = Path(args.degree) / "targets.npy", out / "span.npz"
    n = len(np.load(targets_path, mmap_mode="r"))
    params = json.dumps({"start": args.start, "end": args.end, "chunk": args.chunk, "targets": n})
    heights = range(args.start, args.end + 1)
    chunks = [heights[i:i + args.chunk] for i in range(0, len(heights), args.chunk)]
    first, last, next_chunk = np.full(n, NEVER, np.uint32), np.zeros(n, np.uint32), 0
    if state_path.exists():
        saved = np.load(state_path)
        if str(saved["params"]) != params:
            raise ValueError(f"{state_path} was made with different settings; move it away first")
        first, last, next_chunk = saved["first"].copy(), saved["last"].copy(), int(saved["next_chunk"])
        logger.info("resuming at chunk %d/%d", next_chunk, len(chunks))

    def save(done):
        tmp = out / "span.tmp.npz"
        np.savez(tmp, first=first, last=last, next_chunk=done, params=params)
        os.replace(tmp, state_path)

    started = last_save = time.monotonic()
    begin = next_chunk
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.rest, str(targets_path))) as pool:
        for index, (idx, f, l) in enumerate(pool.map(_span, chunks[begin:], buffersize=args.workers * 4), start=begin):
            first[idx] = np.minimum(first[idx], f)
            last[idx] = np.maximum(last[idx], l)
            now = time.monotonic()
            if now - last_save >= args.checkpoint_seconds:
                save(index + 1)
                last_save = now
            if (index + 1) % 400 == 0 or index + 1 == len(chunks):
                rate = (index + 1 - begin) * args.chunk / max(now - started, 1e-9)
                logger.info("height %d/%d (%.0f blocks/s) | targets seen %d", chunks[index][-1], args.end, rate,
                            int((last > 0).sum()))
    save(len(chunks))
    logger.info("done: %d of %d targets seen", int((first != NEVER).sum()), n)


if __name__ == "__main__":
    main()

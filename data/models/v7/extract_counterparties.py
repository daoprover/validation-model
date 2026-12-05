"""Counterparties of every split_v4 graph's target address, from the GEXF edges (one pass, read-only).

For target address A and every transaction T of its graph (transactions pruned from the graph by
split_v4/prune.pkl are skipped, as the graph cache does):
- A receives in T (and is not among its inputs): T's inputs are SENDERS, T's other outputs are CO_OUTPUTS;
- A spends in T: T's outputs are RECEIVERS, T's other inputs are CO_INPUTS (same owner by the
  common-input heuristic).
Each (counterparty, role) row holds the summed edge amount (satoshi) and the number of transactions.
Addresses are stored as 64-bit blake2b hashes, so features can be computed later without re-reading.

Output (one npz per split chunk) in --out:
  stems (graph address per graph), offsets (row ranges per graph), hash uint64, role uint8,
  amount float64, ntx uint32; plus per graph: transactions (kept), pruned (skipped) counts.
Usage: python data/models/v7/extract_counterparties.py [--workers 10]
"""
import argparse
import hashlib
import json
import os
import pickle
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from dataset.graph_cache import transaction_key

SENDER, RECEIVER, CO_INPUT, CO_OUTPUT = 0, 1, 2, 3
ROLES = ("sender", "receiver", "co_input", "co_output")
_AMOUNT_ATTR = re.compile(rb'<attribute id="([^"]+)" title="amount"')
_EDGE = re.compile(rb'<edge source="([^"]+)" target="([^"]+)"')
_ATTVALUE = re.compile(rb'<attvalue for="([^"]+)" value="([^"]+)"')
_PRUNE = {}


def address_hash(address):
    """64-bit key of an address string (same scheme as transaction_key)."""
    if isinstance(address, str):
        address = address.encode("utf-8")
    return int.from_bytes(hashlib.blake2b(address, digest_size=8).digest(), "big")


def _init(prune_path):
    global _PRUNE
    if prune_path:
        with open(prune_path, "rb") as handle:
            _PRUNE = {stem: set(keys.tolist()) for stem, keys in pickle.load(handle).items()}


def edges_of(path):
    """``{tx: [(address, amount)]}`` for inputs and outputs, streamed line by line."""
    inputs, outputs = defaultdict(list), defaultdict(list)
    amount_id, edge, amount = None, None, 0.0
    with open(path, "rb") as handle:
        for line in handle:
            stripped = line.lstrip()
            if stripped.startswith(b"<edge "):
                match = _EDGE.match(stripped)
                edge, amount = (match.group(1), match.group(2)), 0.0
                if stripped.rstrip().endswith(b"/>"):
                    _add(inputs, outputs, edge, amount)
                    edge = None
            elif edge is not None and stripped.startswith(b"<attvalue "):
                match = _ATTVALUE.match(stripped)
                if match and match.group(1) == amount_id:
                    amount = float(match.group(2))
            elif edge is not None and stripped.startswith(b"</edge>"):
                _add(inputs, outputs, edge, amount)
                edge = None
            elif amount_id is None and stripped.startswith(b"<attribute "):
                match = _AMOUNT_ATTR.match(stripped)
                if match:
                    amount_id = match.group(1)
    return inputs, outputs


def _add(inputs, outputs, edge, amount):
    source, target = edge
    if source.startswith(b"address:"):
        inputs[target].append((source[8:], amount))
    else:
        outputs[source].append((target[8:], amount))


def counterparties(path):
    stem = Path(path).stem
    target = stem.encode("utf-8")
    pruned_keys = _PRUNE.get(stem, ())
    inputs, outputs = edges_of(path)
    rows = defaultdict(lambda: [0.0, 0])
    kept = pruned = 0
    for tx in set(inputs) | set(outputs):
        if pruned_keys and transaction_key(tx.decode("utf-8")) in pruned_keys:
            pruned += 1
            continue
        tx_in, tx_out = inputs.get(tx, []), outputs.get(tx, [])
        spends = any(a == target for a, _ in tx_in)
        receives = not spends and any(a == target for a, _ in tx_out)  # change back to A is not a receipt
        if not (receives or spends):
            continue
        kept += 1
        for role, members, active in ((SENDER, tx_in, receives), (CO_OUTPUT, tx_out, receives),
                                      (RECEIVER, tx_out, spends), (CO_INPUT, tx_in, spends)):
            if not active:
                continue
            seen = set()
            for address, value in members:
                if address == target:
                    continue
                row = rows[(address, role)]
                row[0] += value
                if address not in seen:
                    row[1] += 1
                    seen.add(address)
    keys = list(rows)
    return (stem, kept, pruned,
            np.array([address_hash(a) for a, _ in keys], dtype=np.uint64),
            np.array([r for _, r in keys], dtype=np.uint8),
            np.array([rows[k][0] for k in keys], dtype=np.float64),
            np.array([rows[k][1] for k in keys], dtype=np.uint32))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="/mnt/mydrive/validation-model/v2/split_v4")
    parser.add_argument("--out", default="/mnt/mydrive/validation-model/v7_counterparties")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--chunk", type=int, default=20000)
    args = parser.parse_args()
    split, out = Path(args.split), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for name in ("test", "valid", "train"):
        paths = sorted(str(p) for p in (split / name).iterdir() if p.suffix == ".gexf")
        # Largest files first within each chunk would balance better, but sorted keeps chunks resumable.
        for start in range(0, len(paths), args.chunk):
            target = out / f"{name}_{start // args.chunk:03d}.npz"
            if target.exists():
                continue
            chunk = paths[start:start + args.chunk]
            stems, offsets, kept, pruned, parts = [], [0], [], [], {k: [] for k in ("hash", "role", "amount", "ntx")}
            with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(str(split / "prune.pkl"),)) as pool:
                for stem, n_kept, n_pruned, h, r, a, n in pool.map(counterparties, chunk, chunksize=4):
                    stems.append(stem)
                    kept.append(n_kept)
                    pruned.append(n_pruned)
                    for key, value in zip(("hash", "role", "amount", "ntx"), (h, r, a, n)):
                        parts[key].append(value)
                    offsets.append(offsets[-1] + len(h))
            tmp = out / f"{target.stem}.tmp.npz"
            np.savez(tmp, stems=np.array(stems), offsets=np.array(offsets, dtype=np.int64),
                     transactions=np.array(kept, dtype=np.int64), pruned=np.array(pruned, dtype=np.int64),
                     **{k: np.concatenate(v) if v else np.zeros(0) for k, v in parts.items()})
            os.replace(tmp, target)
            print(json.dumps({"chunk": target.name, "graphs": len(chunk), "rows": offsets[-1],
                              "minutes": round((time.time() - started) / 60, 1)}), flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()

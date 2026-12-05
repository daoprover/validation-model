"""Co-spend label expansion (multi-input heuristic): addresses spent as inputs together with a
labelled anomaly address in one transaction are assumed to have the same owner.

Seeds are training-split anomaly graphs only, so validation and test labels never feed the
expansion. A transaction is skipped when it looks like a CoinJoin (three or more outputs of the
same amount) or a large consolidation (more than ``max_inputs`` input addresses). A seed whose
co-spenders exceed ``max_cluster`` is skipped entirely: a reported address that shares inputs
with hundreds of others is usually an exchange or custodial deposit, not the criminal's wallet.
Candidates that already carry a label or already have a graph are left out.
"""

import json
import os
import pickle
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_EDGE = re.compile(r'<edge source="([^"]+)" target="([^"]+)"[^>]*>\s*<attvalues>\s*<attvalue for="\d+" value="([^"]+)"')
_EDGE_PLAIN = re.compile(r'<edge source="([^"]+)" target="([^"]+)"')
_NAME = re.compile(r'<graph [^>]*name="([^"]*)"')


def co_spenders(path, max_inputs=50, coinjoin_equal_outputs=3):
    """``(label, target address, {co-spending address: shared transactions}, skipped transactions)``."""
    text = Path(path).read_text()
    target = Path(path).stem
    label = (_NAME.search(text) or [None, ""])[1]
    inputs, outputs = defaultdict(set), defaultdict(list)
    for match in _EDGE_PLAIN.finditer(text):
        source, destination = match.group(1), match.group(2)
        if source.startswith("address:") and destination.startswith("transaction:"):
            inputs[destination].add(source[8:])
    for match in _EDGE.finditer(text):
        source, destination, amount = match.groups()
        if source.startswith("transaction:") and destination.startswith("address:"):
            outputs[source].append(amount)
    found, skipped = Counter(), Counter()
    for tx, addresses in inputs.items():
        if target not in addresses or len(addresses) < 2:
            continue
        if len(addresses) > max_inputs:
            skipped["many_inputs"] += 1
            continue
        if outputs[tx] and Counter(outputs[tx]).most_common(1)[0][1] >= coinjoin_equal_outputs:
            skipped["coinjoin"] += 1
            continue
        for address in addresses - {target}:
            found[address] += 1
    return label, target, dict(found), dict(skipped)


def expand(paths, known, max_cluster=200, workers=4):
    """Map every candidate address to the seeds it co-spent with."""
    candidates, seeds_skipped, tx_skipped = defaultdict(list), [], Counter()
    with ProcessPoolExecutor(workers) as pool:
        for label, target, found, skipped in pool.map(co_spenders, paths, chunksize=64):
            tx_skipped.update(skipped)
            if len(found) > max_cluster:
                seeds_skipped.append((target, label, len(found)))
                continue
            for address in found:
                if address not in known:
                    candidates[address].append((target, label))
    return candidates, seeds_skipped, tx_skipped

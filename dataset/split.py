import argparse
import errno
import random
from collections import Counter
import html
import math
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import sys

# Allow ``python dataset/split.py`` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataset.group_split import grouped_train_validation_split
from utils.labels import binary_label


_GRAPH_NAME = re.compile(rb'<graph [^>]*\bname="([^"]*)"')
_TRANSACTION_NODE = re.compile(rb'<node id="(transaction:[^"]*)"')


def read_label_and_transactions(path):
    """``(raw label, {transaction node ids})`` of one GEXF file.

    Streams the file instead of building a networkx graph, so a multi-GB
    graph costs no memory. Falls back to networkx for graphs without
    ``transaction:`` node ids (legacy graphs that mark them by node_type).
    """
    label = None
    transactions = set()
    with open(path, "rb") as handle:
        for line in handle:
            if label is None:
                match = _GRAPH_NAME.search(line)
                if match:
                    label = html.unescape(match.group(1).decode("utf-8"))
                    continue
            match = _TRANSACTION_NODE.search(line)
            if match:
                transactions.add(html.unescape(match.group(1).decode("utf-8")))
    if transactions:
        return label, transactions

    from utils.graph import read_gexf

    graph = read_gexf(path)
    return graph.graph.get("name"), {
        str(node)
        for node, attrs in graph.nodes(data=True)
        if str(node).startswith("transaction:") or str(attrs.get("node_type")) == "1"
    }


def _place(source_file, target, mode):
    if mode == "move":
        shutil.move(source_file, target)
    elif mode == "link":
        try:
            os.link(source_file, target)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            shutil.copy2(source_file, target)  # another disk: hard links are impossible
    else:
        shutil.copy2(source_file, target)


def size_bucket(size_bytes):
    """Log-4 file-size bucket: 0 below 16 KiB, then 16-64 KiB, 64-256 KiB, ... up to 6 (16 MiB and more)."""
    if size_bytes < 16384:
        return 0
    return min(6, 1 + int(math.log(size_bytes / 16384, 4)))


def _refine_groups(bipartite, groups, count, max_group, seed):
    """Split every group of more than ``max_group`` graphs by Louvain on its own subgraph.

    The resolution doubles (up to 64) until a group splits; a group that does not split stays whole.
    """
    import networkx as nx

    refined, stack = [], list(groups)
    while stack:
        group = stack.pop()
        if len(group) <= max_group:
            refined.append(group)
            continue
        nodes = set(group)
        for index in group:
            nodes.update(bipartite[index])
        subgraph = bipartite.subgraph(nodes)
        parts, resolution = [], 1.0
        while resolution <= 64:
            parts = [sorted(node for node in community if node < count)
                     for community in nx.community.louvain_communities(subgraph, seed=seed, resolution=resolution)]
            parts = [part for part in parts if part]
            if len(parts) > 1:
                break
            resolution *= 2
        if len(parts) > 1:
            stack.extend(parts)
        else:
            refined.append(group)
    return refined


def _louvain_groups(transaction_sets, seed, max_group=None):
    """``(groups, shared)``: Louvain communities of the graph/shared-transaction bipartite graph.

    ``shared`` lists the holders of every transaction held by more than one graph.
    """
    import networkx as nx

    count = len(transaction_sets)
    holders = {}
    for index, transactions in enumerate(transaction_sets):
        for transaction in transactions:
            holders.setdefault(transaction, []).append(index)
    shared = [members for members in holders.values() if len(members) > 1]
    del holders

    bipartite = nx.Graph()
    bipartite.add_nodes_from(range(count))
    for position, members in enumerate(shared):
        for index in members:
            bipartite.add_edge(index, count + position)
    communities = nx.community.louvain_communities(bipartite, seed=seed)
    groups = [sorted(node for node in community if node < count) for community in communities]
    groups = [group for group in groups if group]
    if max_group:
        groups = sorted(sorted(group) for group in _refine_groups(bipartite, groups, count, max_group, seed))
    return groups, shared


def community_split(families, sizes, transaction_sets, seed=42, fractions=(0.70, 0.15, 0.15),
                    large_bytes=10_000_000):
    """Family-stratified, leakage-free split; returns ``(partition per graph, dropped indices)``.

    Graphs that share transactions are clustered into communities (Louvain on
    the graph/shared-transaction bipartite graph). Whole communities are
    assigned, largest first, to the split whose share of the community's main
    family (or, for communities of mostly large graphs, whose share of large
    graphs) is furthest below its target. Graphs that still share a
    transaction with another split are then dropped from all but the
    highest-numbered split holding it (test over valid over train), so no
    transaction appears in two splits.
    """
    count = len(families)
    groups, shared = _louvain_groups(transaction_sets, seed)

    rng = random.Random(seed)
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    total_family = Counter(families)
    total_large = sum(1 for size in sizes if size > large_bytes)
    have_family = [Counter() for _ in fractions]
    have_large = [0] * len(fractions)
    partition = [None] * count
    for group in groups:
        family_counts = Counter(families[index] for index in group)
        main = family_counts.most_common(1)[0][0]
        large = sum(1 for index in group if sizes[index] > large_bytes)
        if large * 2 >= len(group):
            deficits = [fractions[p] - have_large[p] / max(total_large, 1) for p in range(len(fractions))]
        else:
            deficits = [fractions[p] - have_family[p][main] / max(total_family[main], 1)
                        for p in range(len(fractions))]
        chosen = max(range(len(fractions)), key=lambda p: (deficits[p], -p))
        for index in group:
            partition[index] = chosen
        have_family[chosen].update(family_counts)
        have_large[chosen] += large

    dropped = set()
    for members in shared:
        splits = {partition[index] for index in members}
        if len(splits) > 1:
            keep = max(splits)
            dropped.update(index for index in members if partition[index] != keep)
    return partition, dropped


def _resolve_eval_conflicts(partition, transaction_sets, shared, train=0):
    """Graphs to move out of the evaluation splits so no transaction is in two of them.

    Greedy: repeatedly takes the evaluation graph with the largest share of its
    transactions also held by another evaluation split, until none is left.
    Small graphs that share one transaction with a big one go before the big one.
    """
    import heapq

    eval_shared = []
    for members in shared:
        members = [index for index in members if partition[index] != train]
        if len({partition[index] for index in members}) > 1:
            eval_shared.append(members)
    holders = [Counter(partition[index] for index in members) for members in eval_shared]
    of_graph = {}
    for position, members in enumerate(eval_shared):
        for index in members:
            of_graph.setdefault(index, []).append(position)

    def crossing(index, position):
        return any(split != partition[index] and number for split, number in holders[position].items())

    cross = {index: sum(crossing(index, position) for position in positions) for index, positions in of_graph.items()}
    size = {index: max(1, len(transaction_sets[index])) for index in of_graph}
    heap = [(-cross[index] / size[index], index) for index in of_graph if cross[index]]
    heapq.heapify(heap)
    moved = set()
    while heap:
        share, index = heapq.heappop(heap)
        if index in moved or not cross[index]:
            continue
        if -share != cross[index] / size[index]:
            heapq.heappush(heap, (-cross[index] / size[index], index))
            continue
        moved.add(index)
        for position in of_graph[index]:
            members = [member for member in eval_shared[position] if member not in moved]
            before = {member: crossing(member, position) for member in members}
            holders[position][partition[index]] -= 1
            for member, was in before.items():
                if was and not crossing(member, position):
                    cross[member] -= 1
                    if cross[member]:
                        heapq.heappush(heap, (-cross[member] / size[member], member))
    return moved


def balanced_split(families, sizes, transaction_sets, seed=42, fractions=(0.70, 0.15, 0.15), max_group=100):
    """Family- and size-balanced split; returns ``(partition, excluded indices, {train index: keys to prune})``.

    1. Louvain communities of transaction-sharing graphs, split again while
       larger than ``max_group`` graphs (``_refine_groups``).
    2. Communities, largest first, go to the split that would be least filled
       relative to its target, averaged over the community's families and
       file-size buckets (``size_bucket``), so every split gets the same mix of
       families and of small and large graphs.
    3. Validation and test never share a transaction: the graphs that would
       (``_resolve_eval_conflicts``) move to train.
    4. Train graphs lose the transactions they share with validation or test
       (the returned prune map, applied by the graph cache), so no transaction
       is in two splits. A train graph with no transaction left is excluded.
    """
    count = len(families)
    groups, shared = _louvain_groups(transaction_sets, seed, max_group)
    rng = random.Random(seed)
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    buckets = [size_bucket(size) for size in sizes]
    total_family, total_bucket = Counter(families), Counter(buckets)
    have_family = [Counter() for _ in fractions]
    have_bucket = [Counter() for _ in fractions]
    partition = [None] * count
    for group in groups:
        family_counts = Counter(families[index] for index in group)
        bucket_counts = Counter(buckets[index] for index in group)

        def fill(p):
            return (sum(n * (have_family[p][f] + n) / (total_family[f] * fractions[p]) for f, n in family_counts.items())
                    + sum(n * (have_bucket[p][b] + n) / (total_bucket[b] * fractions[p])
                          for b, n in bucket_counts.items()), p)

        chosen = min(range(len(fractions)), key=fill)
        for index in group:
            partition[index] = chosen
        have_family[chosen].update(family_counts)
        have_bucket[chosen].update(bucket_counts)

    for index in _resolve_eval_conflicts(partition, transaction_sets, shared):
        partition[index] = 0
    evaluation_transactions = set()
    for index in range(count):
        if partition[index] != 0:
            evaluation_transactions.update(transaction_sets[index])
    prune, excluded = {}, set()
    for index in range(count):
        if partition[index] == 0:
            overlap = evaluation_transactions.intersection(transaction_sets[index])
            if overlap:
                if len(overlap) == len(transaction_sets[index]):
                    excluded.add(index)
                else:
                    prune[index] = overlap
    return partition, excluded, prune


def split_dataset(source, destination, seed=42, move=False, link=False, workers=1, strategy="grouped",
                  max_group=100, cache_index=None):
    """Create a deterministic 70/15/15 train/validation/test split.

    ``source`` is one directory or a list of them (e.g. graphs spread over an
    SSD and an HDD). Files are ordered by name, so the split does not depend
    on which disk a graph landed on. ``link`` hard-links files that are on the
    destination's disk (and copies the rest) instead of copying everything.
    Existing files in the destination are never overwritten.

    ``strategy="grouped"`` keeps every connected group of transaction-sharing
    graphs in one split. ``strategy="community"`` uses ``community_split``:
    families and large graphs are spread over all splits, and the few graphs
    that would leak are left out and listed in ``<destination>/dropped.txt``
    (their files are not touched). ``strategy="balanced"`` uses
    ``balanced_split``: splits with the same family and graph-size mix, train
    graphs pruned of the transactions they share with validation/test (the
    keys are written to ``<destination>/prune.pkl``, which the dataset config
    names as ``prune_transactions``), graphs that cannot be placed go to
    ``<destination>/excluded`` and a summary to ``split_report.json``.

    ``cache_index`` (a graph cache ``index.pkl``) supplies labels and 64-bit
    transaction keys for the graphs it holds (matched by name, size and
    mtime, as hard links are), so only the other graphs are read.
    """
    if strategy not in ("grouped", "community", "balanced"):
        raise ValueError(f"Unknown split strategy: {strategy}")
    sources = [Path(source)] if isinstance(source, (str, Path)) else [Path(item) for item in source]
    destination = Path(destination)
    for directory in sources:
        if not directory.is_dir():
            raise ValueError(f"Dataset directory does not exist: {directory}")

    by_name = {}
    for directory in sources:
        for path in directory.iterdir():
            if path.is_file() and path.suffix == ".gexf":
                if path.name in by_name:
                    raise ValueError(f"{path.name} exists in both {by_name[path.name].parent} and {directory}")
                by_name[path.name] = path
    files = [by_name[name] for name in sorted(by_name)]
    labels = []
    raw_labels = []
    transaction_sets = []
    cached = _cached_labels_and_transactions(files, cache_index) if cache_index else {}
    to_read = [path for path in files if path not in cached]
    if workers > 1 and len(to_read) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            read = dict(zip(to_read, pool.map(read_label_and_transactions, to_read, chunksize=64)))
    else:
        read = {path: read_label_and_transactions(path) for path in to_read}
    if cache_index or strategy == "balanced":  # 64-bit keys, as the graph cache and prune.pkl use
        from dataset.graph_cache import transaction_key

        read = {path: (label, {transaction_key(item) for item in transactions})
                for path, (label, transactions) in read.items()}
    results = [cached[path] if path in cached else read[path] for path in files]
    del cached, read
    for path, (raw_label, transactions) in zip(files, results):
        labels.append(binary_label(raw_label, path))
        raw_labels.append(raw_label)
        transaction_sets.append(transactions)

    if strategy == "balanced":
        return _write_balanced(files, raw_labels, transaction_sets, destination, seed, max_group,
                               "move" if move else "link" if link else "copy")
    if strategy == "community":
        sizes = [path.stat().st_size for path in files]
        partition, dropped = community_split(raw_labels, sizes, transaction_sets, seed=seed)
        splits = {
            name: [files[index] for index in range(len(files)) if partition[index] == position and index not in dropped]
            for position, name in enumerate(("train", "valid", "test"))
        }
        destination.mkdir(parents=True, exist_ok=True)
        dropped_list = destination / "dropped.txt"
        if dropped_list.exists():
            raise FileExistsError(f"{dropped_list} already exists; split into an empty destination")
        dropped_list.write_text("".join(f"{files[index]}\n" for index in sorted(dropped)))
        return _write_splits(splits, destination, "move" if move else "link" if link else "copy")

    indices = list(range(len(files)))
    train_indices, holdout_indices = grouped_train_validation_split(
        indices, labels, transaction_sets, validation_fraction=0.30, seed=seed
    )
    valid_indices, test_indices = grouped_train_validation_split(
        holdout_indices,
        [labels[index] for index in holdout_indices],
        [transaction_sets[index] for index in holdout_indices],
        validation_fraction=0.50,
        seed=seed + 1,
    )
    splits = {
        "train": [files[index] for index in train_indices],
        "valid": [files[index] for index in valid_indices],
        "test": [files[index] for index in test_indices],
    }

    return _write_splits(splits, destination, "move" if move else "link" if link else "copy")


def _write_balanced(files, raw_labels, transaction_sets, destination, seed, max_group, mode):
    import json
    import pickle

    import numpy as np

    sizes = [path.stat().st_size for path in files]
    partition, excluded, prune = balanced_split(raw_labels, sizes, transaction_sets, seed=seed, max_group=max_group)
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("prune.pkl", "split_report.json"):
        if (destination / name).exists():
            raise FileExistsError(f"{destination / name} already exists; split into an empty destination")
    names = ("train", "valid", "test")
    splits = {name: [files[i] for i in range(len(files)) if partition[i] == position and i not in excluded]
              for position, name in enumerate(names)}
    splits["excluded"] = [files[i] for i in sorted(excluded)]
    counts = _write_splits(splits, destination, mode)
    prune_map = {files[i].stem: np.array(sorted(keys), dtype=np.uint64) for i, keys in sorted(prune.items())}
    with open(destination / "prune.pkl", "wb") as handle:
        pickle.dump(prune_map, handle, protocol=pickle.HIGHEST_PROTOCOL)

    def size_stats(indices):
        values = sorted(sizes[i] for i in indices)
        if not values:
            return {}
        return {f"p{q}": values[min(len(values) - 1, len(values) * q // 100)] for q in (25, 50, 75, 90, 99)}

    report = {"seed": seed, "max_group": max_group, "counts": counts, "splits": {}}
    for position, name in enumerate(names):
        indices = [i for i in range(len(files)) if partition[i] == position and i not in excluded]
        report["splits"][name] = {
            "graphs": len(indices),
            "file_bytes": size_stats(indices),
            "size_buckets": dict(sorted(Counter(size_bucket(sizes[i]) for i in indices).items())),
            "families": dict(Counter(raw_labels[i] for i in indices).most_common()),
        }
    pruned = [len(keys) / max(1, len(transaction_sets[i])) for i, keys in prune.items()]
    report["pruned"] = {"graphs": len(prune), "transactions": sum(len(keys) for keys in prune.values()),
                        "median_share": sorted(pruned)[len(pruned) // 2] if pruned else 0.0,
                        "over_half": sum(1 for share in pruned if share > 0.5)}
    (destination / "split_report.json").write_text(json.dumps(report, indent=2))
    return counts


def _cached_labels_and_transactions(files, cache_index):
    """``{path: (raw label, transaction keys)}`` for the files a graph cache index holds."""
    import pickle

    with open(cache_index, "rb") as handle:
        index = pickle.load(handle)
    found = {}
    for path in files:
        stat = path.stat()
        meta = index.get((path.stem, stat.st_size, stat.st_mtime_ns))
        if meta is not None:
            found[path] = (meta["label"], set(meta["transactions"].tolist()))
    return found


def _write_splits(splits, destination, mode):
    for split_name, split_files in splits.items():
        split_directory = destination / split_name
        split_directory.mkdir(parents=True, exist_ok=True)
        for source_file in split_files:
            target = split_directory / source_file.name
            if target.exists():
                raise FileExistsError(f"{target} already exists; split into an empty destination")
            _place(source_file, target, mode)
    return {name: len(items) for name, items in splits.items()}


def main():
    parser = argparse.ArgumentParser(description="Split GEXF graphs into train/valid/test directories")
    parser.add_argument("source", nargs="+", help="Directory (or directories) containing the source .gexf files")
    parser.add_argument("destination", help="Parent directory for the output splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--move", action="store_true", help="Move instead of copying source files")
    parser.add_argument("--link", action="store_true",
                        help="Hard-link files on the destination's disk instead of copying them (others are copied)")
    parser.add_argument("--workers", type=int, default=1, help="Processes that read the graphs")
    parser.add_argument("--strategy", choices=("grouped", "community", "balanced"), default="grouped",
                        help="grouped: whole transaction-sharing groups per split; community: "
                             "family-balanced communities, leaking graphs left out (see dropped.txt); "
                             "balanced: family- and size-balanced, train pruned of shared transactions "
                             "(prune.pkl), unplaceable graphs in excluded/")
    parser.add_argument("--max-group", type=int, default=100,
                        help="balanced: communities larger than this are split again")
    parser.add_argument("--cache-index", help="Graph cache index.pkl to take labels and transactions from")
    args = parser.parse_args()
    counts = split_dataset(args.source, args.destination, seed=args.seed, move=args.move,
                           link=args.link, workers=args.workers, strategy=args.strategy,
                           max_group=args.max_group, cache_index=args.cache_index)
    print(" ".join(f"{name}={count}" for name, count in counts.items()))


if __name__ == "__main__":
    main()

"""Deeper-graph pilot: does more context around an address help the model?

Three versions of the same graphs (same addresses, same train/valid/test membership as
the v2 split, which is leakage-free):

- ``hop1``: the existing graphs (hard links into ``<hop1_root>/<split>``); the labeled
  address, its transactions and the addresses directly on them.
- ``hop15``: hop1 plus whole-chain context on every counterparty address, written as node
  attributes (``dataset.graph_cache.CONTEXT_KEYS``): transaction count, lifetime in blocks,
  a hub flag (more than ``hub_limit`` transactions) and whether the stats are known.
- ``hop2``: hop15 plus up to ``per_counterparty`` transactions of each of the top
  ``counterparties`` non-hub counterparties (largest in-graph flow), taken from the labeled
  address's activity window ``[first tx, last tx + window_days]``. A second-hop
  transaction that a graph of another split already holds is left out, so no
  transaction is shared between splits.

Stages, each resumable, all output under ``output_root``:

=========  ===========================================  ==================
``select``  ``selection.json`` and the hop1 hard links   no node needed
``targets`` ``graphs.pkl`` (counterparties, windows)     no node needed
``count``   ``stats.pkl`` (whole-chain stats)            bitcoind REST
``collect`` ``scan/`` (second-hop transactions)          bitcoind REST
``build``   ``hop15/<split>`` and ``hop2/<split>``       no node needed
=========  ===========================================  ==================
"""

import glob
import json
import logging
import os
import pickle
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SPLITS = ("train", "valid", "test")
DEFAULT_CATEGORIES = ("scam", "extortion", "illicit_service", "theft", "ransomware_reported", "sanctions",
                      "terrorism")


class PilotConfig:
    def __init__(self, path):
        raw = json.loads(Path(path).read_text())
        self.path = str(path)
        self.source_hyperparams = raw["source_hyperparams"]
        self.output_root = Path(raw["output_root"])
        self.hop1_root = Path(raw["hop1_root"])
        self.sizes = {split: tuple(raw["sizes"][split]) for split in SPLITS}
        self.categories = tuple(raw.get("anomaly_categories", DEFAULT_CATEGORIES))
        self.white_lists = raw["white_lists"]
        self.max_graph_nodes = raw.get("max_graph_nodes", 20000)
        self.stats_per_graph = raw.get("stats_per_graph", 300)
        self.counterparties = raw.get("counterparties", 30)
        self.per_counterparty = raw.get("per_counterparty", 10)
        self.window_days = raw.get("window_days", 7)
        self.hub_limit = raw.get("hub_limit", 200)
        self.seed = raw.get("seed", 42)
        self.workers = raw.get("workers", 6)
        scan = raw.get("scan", {})
        self.start_block = scan.get("start_block", 0)
        self.end_block = scan.get("end_block")
        self.scan_workers = scan.get("workers", 10)
        self.chunk_size = scan.get("chunk_size", 25)

    def file(self, name):
        return self.output_root / name


# --- select -------------------------------------------------------------------

def choose(candidates, count, seed):
    """``count`` items of ``candidates`` (sorted first, so the choice does not depend on listing order)."""
    ordered = sorted(candidates)
    if len(ordered) <= count:
        return ordered
    return sorted(random.Random(seed).sample(ordered, count))


def select(config, logger):
    """Pick the pilot graphs from the v2 split and hard-link them as the hop1 version."""
    from sklearn.preprocessing import LabelEncoder

    from dataset.graph_cache import list_graphs
    from evaluation.families import WHITE, category_of
    from models.gnn.gat.hyperparams import GatHyperParams
    from models.gnn.gat.train_gat import cached_dataset, graph_cache

    path = config.file("selection.json")
    if path.exists():
        logger.info("Selection exists: %s", path)
        return json.loads(path.read_text())
    whites = set()
    for white_list in sorted(glob.glob(config.white_lists)):
        whites |= set(json.loads(Path(white_list).read_text())["addresses"])
    logger.info("White addresses eligible (era-matched lists %s): %s", config.white_lists, len(whites))

    hyperparams = GatHyperParams(config.source_hyperparams)
    cache = graph_cache(hyperparams, logger)
    encoder = LabelEncoder().fit(["anomaly", "white"])
    selection = []
    for offset, split in enumerate(SPLITS):
        directory = getattr(hyperparams.dataset, split)
        dataset = cached_dataset(hyperparams, directory, encoder, logger, cache)
        paths = {Path(p).stem: p for p in list_graphs(directory)}
        anomalies, white = [], []
        for key, meta in zip(dataset.keys, dataset.meta):
            address, raw = key[0], meta["label"]
            if meta["full_nodes"] > config.max_graph_nodes or not meta["has_target"]:
                continue
            if raw == WHITE:
                if address in whites:
                    white.append((address, raw))
            elif category_of(raw) in config.categories:
                anomalies.append((address, raw))
        n_anomaly, n_white = config.sizes[split]
        chosen = (choose(anomalies, n_anomaly, config.seed + offset)
                  + choose(white, n_white, config.seed + 100 + offset))
        logger.info("%s: %s/%s anomalies and %s/%s whites eligible -> chosen %s", split, n_anomaly,
                    len(anomalies), n_white, len(white), len(chosen))
        target_dir = config.hop1_root / split
        target_dir.mkdir(parents=True, exist_ok=True)
        for address, raw in chosen:
            link = target_dir / f"{address}.gexf"
            if not link.exists():
                os.link(paths[address], link)
            selection.append({"split": split, "address": address, "label": raw, "path": paths[address]})
    config.output_root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(selection))
    return selection


# --- targets ------------------------------------------------------------------

def graph_summary(path, address, stats_per_graph):
    """Counterparties of one graph ranked by in-graph flow, its transaction ids and time window."""
    from dataset.graph_cache import parse_gexf
    from utils.features import _as_float

    _, node_ids, node_attrs, edges = parse_gexf(path)
    target = f"address:{address}"
    flows = []
    transactions = []
    for node_id, attrs in zip(node_ids, node_attrs):
        if node_id.startswith("transaction:"):
            transactions.append(node_id.split(":", 2)[1])
        elif node_id.startswith("address:") and node_id != target:
            flow = _as_float(attrs.get("total_sent")) + _as_float(attrs.get("total_received"))
            flows.append((-flow, node_id[len("address:"):]))
    flows.sort()
    times = [_as_float(attrs.get("timestamp")) for _, _, attrs in edges]
    times = [t for t in times if t > 0]
    return {
        "counterparties": [(name, -negative) for negative, name in flows[:stats_per_graph]],
        "transactions": transactions,
        "window": (min(times), max(times)) if times else None,
    }


def _summary_task(task):
    path, address, stats_per_graph = task
    return address, graph_summary(path, address, stats_per_graph)


def targets(config, logger):
    """Parse every selected graph once: counterparties, transaction ids, activity window."""
    from utils.bitcoin_codec import address_to_script

    path = config.file("graphs.pkl")
    if path.exists():
        logger.info("Targets exist: %s", path)
        with open(path, "rb") as handle:
            return pickle.load(handle)
    selection = json.loads(config.file("selection.json").read_text())
    summaries = {}
    tasks = [(item["path"], item["address"], config.stats_per_graph) for item in selection]
    with ProcessPoolExecutor(max_workers=config.workers) as pool:
        for done, (address, summary) in enumerate(pool.map(_summary_task, tasks, chunksize=8), start=1):
            summaries[address] = summary
            if done % 1000 == 0 or done == len(tasks):
                logger.info("targets: parsed %s/%s graphs", done, len(tasks))
    scripts = {}
    undecodable = 0
    for summary in summaries.values():
        for name, _ in summary["counterparties"]:
            if name in scripts:
                continue
            script = address_to_script(name)
            if script is None:
                undecodable += 1
            else:
                scripts[name] = script
    logger.info("Counterparties: %s unique addresses with a script, %s without", len(scripts), undecodable)
    result = {"graphs": summaries, "scripts": scripts}
    with open(path, "wb") as handle:
        pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return result


# --- count and collect (bitcoind REST) ----------------------------------------

def _node(config):
    from models.gnn.gat.hyperparams import GatHyperParams

    return GatHyperParams(config.source_hyperparams).dataset.node.bitcoind_url.rstrip("/")


def _end_block(config, base_url):
    if config.end_block is not None:
        return config.end_block
    import urllib.request

    with urllib.request.urlopen(f"{base_url}/rest/chaininfo.json", timeout=60) as response:
        return json.loads(response.read())["blocks"]


def count(config, logger):
    """Whole-chain ``[count, first height, last height]`` of every counterparty."""
    from index.block_scan import count_transactions

    path = config.file("stats.pkl")
    if path.exists():
        logger.info("Stats exist: %s", path)
        with open(path, "rb") as handle:
            return pickle.load(handle)
    data = targets(config, logger)
    base_url = _node(config)
    end_block = _end_block(config, base_url)
    scripts = data["scripts"]
    (config.output_root / "scan").mkdir(parents=True, exist_ok=True)
    params = {"pass": "pilot-count", "start_block": config.start_block, "end_block": end_block,
              "targets": len(scripts), "chunk_size": config.chunk_size}
    logger.info("Count pass: %s addresses, blocks %s..%s, %s workers", len(scripts), config.start_block, end_block,
                config.scan_workers)
    by_script = count_transactions(
        base_url, frozenset(scripts.values()), config.start_block, end_block, config.scan_workers, config.chunk_size,
        str(config.output_root / "scan" / "count_checkpoint.pkl"), params, logger, with_heights=True)
    address_of = {script: name for name, script in scripts.items()}
    stats = {address_of[script]: tuple(values) for script, values in by_script.items()}
    with open(path, "wb") as handle:
        pickle.dump({"end_block": end_block, "stats": stats}, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return {"end_block": end_block, "stats": stats}


def second_hop_sources(summaries, stats, counterparties, hub_limit):
    """``{graph address: [counterparty, ...]}``: the top non-hub counterparties of each graph by flow."""
    chosen = {}
    for address, summary in summaries.items():
        picked = []
        for name, _ in summary["counterparties"]:
            entry = stats.get(name)
            if entry is not None and entry[0] <= hub_limit:
                picked.append(name)
                if len(picked) == counterparties:
                    break
        chosen[address] = picked
    return chosen


def _scan_params(config, end_block, eligible):
    return {"pass": "pilot-collect", "start_block": config.start_block, "end_block": end_block,
            "targets": len(eligible), "chunk_size": config.chunk_size, "hub_limit": config.hub_limit}


def collect(config, logger):
    """Every transaction of the chosen second-hop counterparties (all have at most ``hub_limit``)."""
    from index.block_scan import scan_chain

    data = targets(config, logger)
    counted = count(config, logger)
    sources = second_hop_sources(data["graphs"], counted["stats"], config.counterparties, config.hub_limit)
    eligible = frozenset(data["scripts"][name] for names in sources.values() for name in names)
    first = min((counted["stats"][name][1] for names in sources.values() for name in names),
                default=config.start_block)
    start_block = max(config.start_block, first)
    logger.info("Collect pass: %s second-hop addresses from blocks %s..%s", len(eligible), start_block,
                counted["end_block"])
    params = _scan_params(config, counted["end_block"], eligible)
    params["start_block"] = start_block
    scan_dir = config.output_root / "scan"
    state = scan_chain(_node(config), eligible, start_block, counted["end_block"], config.hub_limit,
                       config.scan_workers, config.chunk_size, str(scan_dir / "scan_checkpoint.pkl"), params, logger,
                       shard_dir=scan_dir / "shards")
    (scan_dir / "collect_done.json").write_text(json.dumps({"params": params, "addresses": len(eligible),
                                                            "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}))
    return state


# --- build --------------------------------------------------------------------

def pick_second_hop(transactions, window, window_days, existing, limit):
    """Up to ``limit`` transactions inside ``[start, end + window_days]``, earliest first, not in ``existing``."""
    if window is None:
        return []
    start, end = window[0], window[1] + window_days * 86400
    inside = [tx for tx in transactions
              if start <= float(tx.get("time") or 0) <= end and tx.get("hash") not in existing]
    inside.sort(key=lambda tx: (float(tx.get("time") or 0), tx.get("hash")))
    return inside[:limit]


def filter_cross_split(extras_by_split, base_keys_by_split, key_of):
    """Drop second-hop transactions held by any graph of another split (splits processed in ``SPLITS`` order).

    ``extras_by_split[split][graph] = [tx or hash, ...]``; ``base_keys_by_split[split]`` are the transaction keys
    the split's graphs already hold. Returns the filtered mapping and the number dropped.
    """
    accepted = {split: set() for split in extras_by_split}
    filtered = {split: {} for split in extras_by_split}
    dropped = 0
    for split in SPLITS:
        if split not in extras_by_split:
            continue
        others = [s for s in extras_by_split if s != split]
        for graph, transactions in extras_by_split[split].items():
            kept = []
            for tx in transactions:
                key = key_of(tx if isinstance(tx, str) else tx["hash"])
                if any(key in base_keys_by_split.get(s, ()) or key in accepted[s] for s in others):
                    dropped += 1
                    continue
                accepted[split].add(key)
                kept.append(tx)
            filtered[split][graph] = kept
    return filtered, dropped


def context_attributes(stats, name, hub_limit, end_block, hop):
    entry = stats.get(name)
    if entry is None:
        return {"ctx_tx_count": 0.0, "ctx_lifetime_blocks": 0.0, "ctx_hub": 0.0, "ctx_known": 0.0, "hop": float(hop)}
    total, first, last = entry
    return {"ctx_tx_count": float(total), "ctx_lifetime_blocks": float(max(last - first, 0)),
            "ctx_hub": float(total > hub_limit), "ctx_known": 1.0, "hop": float(hop)}


def add_context(graph, target, stats, hub_limit, end_block, transaction_hop=1.0):
    """Set ``CONTEXT_KEYS`` on every node of a hop1 graph (in place)."""
    target_node = f"address:{target}"
    for node, attrs in graph.nodes(data=True):
        if node.startswith("address:"):
            hop = 0 if node == target_node else 1
            attrs.update(context_attributes(stats, node[len("address:"):], hub_limit, end_block, hop))
        else:
            attrs.update({"ctx_tx_count": 0.0, "ctx_lifetime_blocks": 0.0, "ctx_hub": 0.0, "ctx_known": 0.0,
                          "hop": float(transaction_hop)})


def merge_transactions(graph, transactions, stats, hub_limit, end_block):
    """Add second-hop transactions (blockchain.info layout) to a hop1.5 graph, keeping its aggregates right."""
    from utils.graph import GraphHelper

    extra = GraphHelper(logging.getLogger(__name__)).build_transaction_graph(transactions)
    summed = ("total_sent", "total_received", "num_transactions", "total_fees")
    for node, attrs in extra.nodes(data=True):
        if node.startswith("transaction:"):
            if graph.has_node(node):
                continue
            graph.add_node(node, **attrs, ctx_tx_count=0.0, ctx_lifetime_blocks=0.0, ctx_hub=0.0, ctx_known=0.0,
                           hop=2.0)
        elif graph.has_node(node):
            current = graph.nodes[node]
            for key in summed:
                current[key] = float(current.get(key, 0.0)) + float(attrs[key])
            current["last_transaction_time"] = max(float(current.get("last_transaction_time", 0.0)),
                                                   float(attrs["last_transaction_time"]))
            count = current["num_transactions"]
            current["avg_transaction_value"] = (current["total_sent"] + current["total_received"]) / count if count else 0.0
        else:
            graph.add_node(node, **attrs, **context_attributes(stats, node[len("address:"):], hub_limit, end_block, 2))
    for source, destination, attrs in extra.edges(data=True):
        if not graph.has_edge(source, destination):
            graph.add_edge(source, destination, **attrs)


def _build_task(task):
    import networkx as nx

    from utils.graph import GraphHelper

    path, address, split, extras_path, stats, hub_limit, end_block, roots = task
    outputs = [Path(roots["hop15"]) / split / f"{address}.gexf", Path(roots["hop2"]) / split / f"{address}.gexf"]
    if all(output.exists() for output in outputs):
        return "existing", 0
    transactions = read_frames(extras_path) if extras_path and os.path.exists(extras_path) else []
    transactions.sort(key=lambda tx: (float(tx.get("time") or 0), tx["hash"]))
    helper = GraphHelper(logging.getLogger(__name__))
    from utils.graph import read_gexf

    graph = read_gexf(path)
    label = graph.graph.get("name")
    add_context(graph, address, stats, hub_limit, end_block)
    helper.save_transaction_graph_to_gexf(graph, str(outputs[0]), label)
    before = graph.number_of_nodes()
    merge_transactions(graph, transactions, stats, hub_limit, end_block)
    helper.save_transaction_graph_to_gexf(graph, str(outputs[1]), label)
    return "written", graph.number_of_nodes() - before


def read_frames(path):
    """Concatenate the pickled lists appended to ``path``."""
    items = []
    with open(path, "rb") as handle:
        while True:
            try:
                items.extend(pickle.load(handle))
            except EOFError:
                return items


def _second_hop_extras(config, data, sources, state, selection, logger):
    """Write ``<output_root>/extras/<graph>.pkl`` with each graph's second-hop transactions.

    Streams the scan shards twice (choose hashes, then write the chosen transactions), so memory
    holds hashes only. Returns ``{"transactions": kept, "dropped_cross_split": dropped}``.
    """
    from dataset.graph_cache import transaction_key
    from index.block_scan import collect_transactions

    extras_dir = config.output_root / "extras"
    summary_path = extras_dir / "extras.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text())
    wanted = defaultdict(list)  # counterparty -> graphs that take its transactions
    for graph_address, names in sources.items():
        for name in names:
            wanted[name].append(graph_address)
    address_of = {script: name for name, script in data["scripts"].items()}
    summaries = data["graphs"]

    chosen = defaultdict(set)
    for index, shard in enumerate(collect_transactions(state, config.hub_limit)):
        for script, transactions in shard.items():
            for graph_address in wanted.get(address_of.get(script), ()):
                summary = summaries[graph_address]
                for tx in pick_second_hop(transactions, summary["window"], config.window_days,
                                          summary["transactions"], config.per_counterparty):
                    chosen[graph_address].add(tx["hash"])
        logger.info("extras: chose transactions from shard %s/%s", index + 1, state.shard_count)
    split_of = {item["address"]: item["split"] for item in selection}
    by_split = {split: {} for split in SPLITS}
    for graph_address, hashes in chosen.items():
        by_split[split_of[graph_address]][graph_address] = sorted(hashes)
    del chosen
    base_keys = {split: set() for split in SPLITS}
    for item in selection:
        base_keys[item["split"]].update(
            transaction_key(f"transaction:{tx}") for tx in summaries[item["address"]]["transactions"])
    filtered, dropped = filter_cross_split(by_split, base_keys, lambda tx: transaction_key(f"transaction:{tx}"))
    del by_split, base_keys
    keep = {graph: set(hashes) for split in filtered.values() for graph, hashes in split.items() if hashes}
    kept = sum(len(hashes) for hashes in keep.values())
    logger.info("Second hop: %s transactions kept, %s dropped because another split holds them", kept, dropped)
    del filtered

    temporary = config.output_root / "extras.partial"
    if temporary.exists():  # a run interrupted while writing: set it aside, never append to it
        temporary.rename(temporary.with_name(f"extras.partial.stale_{time.strftime('%Y%m%d_%H%M%S')}"))
    temporary.mkdir(parents=True)
    written = 0
    for index, shard in enumerate(collect_transactions(state, config.hub_limit)):
        buffers = defaultdict(list)
        for script, transactions in shard.items():
            for graph_address in wanted.get(address_of.get(script), ()):
                need = keep.get(graph_address)
                if not need:
                    continue
                for tx in transactions:
                    if tx["hash"] in need:
                        need.discard(tx["hash"])
                        buffers[graph_address].append(tx)
        for graph_address, transactions in buffers.items():
            with open(temporary / f"{graph_address}.pkl", "ab") as handle:
                pickle.dump(transactions, handle, protocol=pickle.HIGHEST_PROTOCOL)
            written += len(transactions)
        logger.info("extras: wrote shard %s/%s (%s transactions so far)", index + 1, state.shard_count, written)
    summary = {"transactions": written, "dropped_cross_split": dropped}
    (temporary / "extras.json").write_text(json.dumps(summary))
    temporary.rename(extras_dir)
    return summary


def build(config, logger):
    """Write the hop15 and hop2 graph versions."""
    from index.block_scan import ScanState

    data = targets(config, logger)
    counted = count(config, logger)
    stats, end_block = counted["stats"], counted["end_block"]
    selection = json.loads(config.file("selection.json").read_text())
    sources = second_hop_sources(data["graphs"], stats, config.counterparties, config.hub_limit)
    eligible = frozenset(data["scripts"][name] for names in sources.values() for name in names)
    scan_dir = config.output_root / "scan"
    done = json.loads((scan_dir / "collect_done.json").read_text())
    state = ScanState.load(str(scan_dir / "scan_checkpoint.pkl"), done["params"])
    if done["addresses"] != len(eligible):
        raise ValueError("The collect pass was made for a different set of second-hop addresses")
    for summary in data["graphs"].values():
        summary["transactions"] = set(summary["transactions"])
    extras = _second_hop_extras(config, data, sources, state, selection, logger)
    extras_dir = config.output_root / "extras"

    roots = {"hop15": str(config.output_root / "hop15"), "hop2": str(config.output_root / "hop2")}
    for version in roots.values():
        for split in SPLITS:
            Path(version, split).mkdir(parents=True, exist_ok=True)

    def tasks():
        for item in selection:
            names = [name for name, _ in data["graphs"][item["address"]]["counterparties"]]
            yield (item["path"], item["address"], item["split"], str(extras_dir / f"{item['address']}.pkl"),
                   {name: stats[name] for name in names if name in stats}, config.hub_limit, end_block, roots)

    outcomes = defaultdict(int)
    added = 0
    with ProcessPoolExecutor(max_workers=config.workers) as pool:
        for index, (outcome, new_nodes) in enumerate(
                pool.map(_build_task, tasks(), buffersize=config.workers * 4), start=1):
            outcomes[outcome] += 1
            added += new_nodes
            if index % 1000 == 0 or index == len(selection):
                logger.info("build: %s/%s graphs (%s)", index, len(selection), dict(outcomes))
    manifest = {"graphs": dict(outcomes), "second_hop_transactions": extras["transactions"],
                "dropped_cross_split": extras["dropped_cross_split"], "nodes_added": added,
                "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    config.file("build_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


STAGES = {"select": select, "targets": targets, "count": count, "collect": collect, "build": build}


def run(config_path, stages, logger):
    config = PilotConfig(config_path)
    results = {}
    for stage in stages:
        if stage not in STAGES:
            raise ValueError(f"Unknown pilot stage {stage!r}; choose from {list(STAGES)}")
        logger.info("Pilot stage %s", stage)
        results[stage] = STAGES[stage](config, logger)
    return results

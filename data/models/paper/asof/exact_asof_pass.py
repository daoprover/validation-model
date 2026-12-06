"""Exact as-of chain statistics (paper run, plan v1.1 C4/C5): one block-ordered pass with running counters.

The approximate as-of tables (data/models/v8/build_node_chain_asof.py, data/models/v7/ablation_chain_asof.py)
scale each counterparty's TIP count by the share of its lifetime that had passed, so they still contain the
tip rate and the tip receive share (W2 audit §2.2). This pass counts instead. For every address of the v7
counterparty set (v7_chain_degree/targets.npy, 156,820,326 sorted blake2b hashes) it keeps, while it reads
the blocks 0..END in order through bitcoind REST:

    tx    transactions the address appears in (input or output; once per transaction)   - as chain_degree.py
    recv  transactions paying it                                                         - as chain_degree.py
    first / last  height of its first / latest transaction                               - as chain_span.py

Right after block h is applied, every graph whose last transaction is in block h is answered with the
counters as they stand, i.e. counted up to and including the graph's own last block:

* the node table, same layout and row order as node_chain_v1.npy (v8_node_chain mapping, columns logd,
  lograte, loglife, recv_share, formulas of build_node_chain_features.node_features);
* exact v4a: the 21 ca_* columns of models.tabular.features.CHAIN_ASOF (formulas of ablation_chain_asof:
  counts = exact counts instead of tip count x lifetime share; age = h - first);
* exact v5a: the 18 cd_* + 15 cs_* columns of set v5 (formulas of ablation_chain_degree / ablation_chain_shape)
  from the exact counts, lifetime (last as of h - first + 1) and receive share,
  over the v7_counterparties rows (roles sender, receiver, co_output).

Graph heights: the height of the block of each graph's last kept transaction. A transaction's time in the
records is its block's header time, so the height is the block whose raw header time equals max_ts (the
latest such block if several share the time); otherwise (never expected) the last block whose monotonised
time is <= max_ts. Input: --meta runs/graph_meta.npz (columns graph_id, max_ts; W1 meta pass) or --heights
<npz with stems, heights>. Graphs without a time are answered at the tip and flagged (height_source 2).

Outputs in --out (default /mnt/mydrive/validation-model/paper_run/asof_exact), never overwritten:
    node_chain_exact_v1.npy, node_chain_exact_v1_index.npz (stems, offsets, columns, height, height_source,
    unseen), chain_asof_exact_v1.npz and chain_activity_exact_v1.npz (addresses, names, values: the layout of
    the v4a / v5 tables), heights_exact_v1.npz, pass_report.json (timing, counts, end-of-pass checks).
A checkpoint (counters + answered graphs) is written every --checkpoint-minutes into <out>/checkpoint and the
pass resumes from it after a reboot.

End-of-pass checks (in pass_report.json): the final counters equal degree.npz (tx, recv) and span.npz (first,
last) exactly; the node index (stems, offsets) equals node_chain_v1_index.npz. ``validate`` then checks a
sample: exact <= tip counts everywhere, exact == tip for graphs whose counterparties were all inactive after
the graph's height, and the stats of the outputs.

Commands (working directory = the main repository; this dev tree first on sys.path):
    run       the pass (disk slot, ~12-17 GB RAM: run with systemd-run -p MemoryMax=20G, never next to a GNN)
              --limit N: dry run on the N graphs with the lowest heights; the scan stops at the highest of
              them and the outputs go to <out>/dryrun_<time>/ (no tables in --out)
    timing    reads --count blocks from --start and prints blocks/s and hits per block (runtime projection)
    export-features  after the pass: v4a_exact / v5a_exact matrices next to W1's export (CPU, seconds)
    tip-check formula parity without a pass: tip counters at the tip height must reproduce node_chain_v1 and
              chain_degree_v2 (set v5) for a sample of graphs (reads targets/degree/span, a few chunks)
    validate  checks the written outputs against the tip tables on a sample of graphs
"""

import argparse
import glob
import importlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

DEV_TREE = Path(__file__).resolve().parents[4]
V7_DIR = DEV_TREE / "data" / "models" / "v7"
V8_DIR = DEV_TREE / "data" / "models" / "v8"
for _path in (str(V8_DIR), str(V7_DIR), str(DEV_TREE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def pin_dev_packages():
    """Import the dev tree's packages before any v7 module runs ``sys.path.insert(0, ".")`` (the main
    repository). Called in the main process only: block workers (forkserver re-imports this module) need
    numpy and chain_degree, not torch."""
    import dataset.node_chain  # noqa: F401
    import evaluation.families  # noqa: F401
    import models.tabular.features  # noqa: F401

END = 975359
NEVER = np.iinfo(np.uint32).max
DEGREE_DIR = "/mnt/mydrive/validation-model/v7_chain_degree"
SPAN_DIR = "/mnt/mydrive/validation-model/v7_chain_span"
NODE_INDEX_DIR = "/mnt/mydrive/validation-model/v8_node_chain"
COUNTERPARTY_DIR = "/mnt/mydrive/validation-model/v7_counterparties"
CHAIN_FEATURES = "/mnt/mydrive/validation-model/v2/split_v4/chain_features"
OUT_DIR = "/mnt/mydrive/validation-model/paper_run/asof_exact"
REST = "http://127.0.0.1:8332"
NODE_TABLE = "node_chain_exact_v1.npy"
NODE_INDEX = "node_chain_exact_v1_index.npz"
ASOF_TABLE = "chain_asof_exact_v1.npz"
ACTIVITY_TABLE = "chain_activity_exact_v1.npz"
HEIGHTS = "heights_exact_v1.npz"
USED_ROLES = (0, 1, 3)  # sender, receiver, co_output (ablation_chain_degree.USED_ROLES)
ROLES = ("sender", "receiver", "co_input", "co_output")
SERVICE, ONE_SHOT, MEGA = 1000, 2, 100_000  # ablation_chain_degree / ablation_chain_shape
HEIGHT_EXACT, HEIGHT_MONOTONE, HEIGHT_UNKNOWN = 0, 1, 2

log = logging.getLogger("exact-asof")


# --- heights ------------------------------------------------------------------------------------------

def exact_heights(max_ts, block_times):
    """``(height float, source uint8)`` per graph from its last transaction time (unix s; NaN = unknown)."""
    max_ts = np.asarray(max_ts, dtype=np.float64)
    times = np.asarray(block_times, dtype=np.int64)
    height = np.full(len(max_ts), np.nan)
    source = np.full(len(max_ts), HEIGHT_UNKNOWN, dtype=np.uint8)
    known = ~np.isnan(max_ts)
    # Latest block whose raw header time equals the timestamp.
    order = np.lexsort((np.arange(len(times)), times))  # by time, then height
    sorted_times = times[order]
    ts = np.round(max_ts[known]).astype(np.int64)
    right = np.searchsorted(sorted_times, ts, side="right")
    hit = (right > 0) & (sorted_times[np.maximum(right - 1, 0)] == ts)
    exact = np.where(hit, order[np.maximum(right - 1, 0)], -1)
    # Fallback: last block whose monotonised time is <= the timestamp.
    monotone = np.searchsorted(np.maximum.accumulate(times), ts, side="right") - 1
    values = np.where(hit, exact, monotone).astype(np.float64)
    height[known] = values
    source[known] = np.where(hit, HEIGHT_EXACT, HEIGHT_MONOTONE)
    return height, source


def heights_from_meta(meta_path, block_times_path=f"{SPAN_DIR}/block_times.npy"):
    """``{stem: (height, source)}`` from graph_meta (graph_id, max_ts) and the block header times."""
    meta = np.load(meta_path, allow_pickle=False)
    stems = meta["graph_id"].tolist()
    height, source = exact_heights(meta["max_ts"], np.load(block_times_path))
    return {s: (h, int(src)) for s, h, src in zip(stems, height.tolist(), source.tolist())}


def heights_from_file(path):
    z = np.load(path, allow_pickle=False)
    source = z["source"] if "source" in z.files else np.zeros(len(z["stems"]), dtype=np.uint8)
    return {s: (float(h), int(src)) for s, h, src in zip(z["stems"].tolist(), z["heights"].tolist(), source.tolist())}


# --- block hits (worker side) -------------------------------------------------------------------------

def block_hits(height, transactions, spent, hash_of, targets):
    """``(height, any_idx, any_count, recv_idx, recv_count)`` of one block: target rows seen in it.

    Counting is that of chain_degree._count: per transaction, the address set of its outputs and of its
    spent outputs, each address once per transaction; ``recv`` counts the transactions paying it."""
    any_hashes, recv_hashes = [], []
    for position, tx in enumerate(transactions):
        outputs = {h for h in (hash_of(s) for _, s in tx.outputs) if h is not None}
        inputs = {h for h in (hash_of(s) for _, s in spent[position]) if h is not None}
        recv_hashes.extend(outputs)
        any_hashes.extend(outputs | inputs)
    result = [height]
    for hashes in (any_hashes, recv_hashes):
        h = np.array(hashes, dtype=np.uint64)
        if len(h) == 0 or len(targets) == 0:
            result.extend((np.zeros(0, np.int64), np.zeros(0, np.uint32)))
            continue
        k = np.minimum(np.searchsorted(targets, h), len(targets) - 1)
        hit = targets[k] == h
        idx, counts = np.unique(k[hit], return_counts=True)
        result.extend((idx.astype(np.int64), counts.astype(np.uint32)))
    return tuple(result)


def _worker_init(base_url, targets_path):  # pragma: no cover - needs bitcoind
    import chain_degree

    chain_degree._init(base_url, targets_path)


def _worker_chunk(heights):  # pragma: no cover - needs bitcoind
    import chain_degree
    from index.block_scan import _fetch_block

    base_url, targets = chain_degree._STATE["base_url"], chain_degree._STATE["targets"]
    out = []
    for height in heights:
        _, _, transactions, spent = _fetch_block(base_url, height)
        out.append(block_hits(height, transactions, spent, chain_degree._hash_of, targets))
    return out


def rest_source(rest, targets_path, workers, chunk=25):  # pragma: no cover - needs bitcoind
    """A block source for ``run_pass``: ``source(start, stop)`` yields block_hits results in height order."""
    from concurrent.futures import ProcessPoolExecutor

    def source(start, stop):
        heights = range(start, stop + 1)
        chunks = [heights[i:i + chunk] for i in range(0, len(heights), chunk)]
        with ProcessPoolExecutor(workers, initializer=_worker_init, initargs=(rest, str(targets_path))) as pool:
            for results in pool.map(_worker_chunk, chunks, buffersize=workers * 4):
                yield from results
    return source


# --- counters and answers (main process) ---------------------------------------------------------------

class Counters:
    """Running per-address counters over the target set (uint32, as the tip tables)."""

    def __init__(self, n):
        self.tx = np.zeros(n, np.uint32)
        self.recv = np.zeros(n, np.uint32)
        self.first = np.full(n, NEVER, np.uint32)
        self.last = np.zeros(n, np.uint32)

    def apply(self, height, any_idx, any_count, recv_idx, recv_count):
        self.tx[any_idx] += any_count  # indices are unique within a block (np.unique)
        self.recv[recv_idx] += recv_count
        new = any_idx[self.first[any_idx] == NEVER]
        self.first[new] = height
        self.last[any_idx] = height

    def arrays(self):
        return {"tx": self.tx, "recv": self.recv, "first": self.first, "last": self.last}


def node_values(idx, tx, recv, first, last):
    """``([len(idx), 4] float32, unseen count)``: the node statistics (build_node_chain_features.node_features)
    of table rows ``idx`` (-1 = no address) from counters; addresses not yet seen get zeros (no statistics)."""
    known = idx >= 0
    k = np.where(known, idx, 0)
    d = np.asarray(tx[k], dtype=np.float64)
    seen = known & (d > 0)
    life = np.asarray(last[k], dtype=np.float64) - np.asarray(first[k], dtype=np.float64) + 1.0
    out = np.zeros((len(idx), 4), dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[:, 0] = np.log1p(d)
        out[:, 1] = np.log(np.maximum(d, 1.0) / np.maximum(life, 1.0))
        out[:, 2] = np.log(np.maximum(life, 1.0))
        out[:, 3] = np.asarray(recv[k], dtype=np.float64) / np.maximum(d, 1.0)
    out[~seen] = 0.0
    return out, int((known & ~seen).sum())


AGG_ZERO = ("count", "value", "logd_sum", "service", "service_value", "one_shot", "logage_sum", "lograte_sum",
            "loglife_sum", "share_sum", "unspent_sum", "middle_sum", "mega_sum", "logd_sq_sum", "logd_value")
AGG_INIT = {"logd_max": 0.0, "lograte_max": -np.inf, "logd_min": np.inf}


def new_aggregates(n):
    agg = {}
    for r in USED_ROLES:
        for name in AGG_ZERO:
            agg[f"{ROLES[r]}_{name}"] = np.zeros(n)
        for name, start in AGG_INIT.items():
            agg[f"{ROLES[r]}_{name}"] = np.full(n, start)
    return agg


def aggregate_rows(agg, graphs, local, k, roles, amounts, h_rows, tx, recv, first, last):
    """Per-graph sums of the counterparty rows of ``graphs`` (``local``: position in ``graphs`` per row) into
    ``agg`` (arrays over all graphs). Returns the number of rows whose address was not seen yet."""
    n = len(graphs)
    d = np.asarray(tx[k], dtype=np.float64)
    r_ = np.asarray(recv[k], dtype=np.float64)
    f = np.asarray(first[k], dtype=np.float64)
    l_ = np.asarray(last[k], dtype=np.float64)
    unseen = d == 0
    if unseen.any():  # never expected with exact heights: count once, no age, no lifetime
        d, f, l_, r_ = d.copy(), f.copy(), l_.copy(), r_.copy()
        d[unseen], r_[unseen], f[unseen], l_[unseen] = 1.0, 0.0, h_rows[unseen], h_rows[unseen]
    logd = np.log1p(d)
    service, one_shot = d >= SERVICE, d <= ONE_SHOT
    logage = np.log1p(np.maximum(h_rows - f, 0.0))
    life = l_ - f + 1.0
    loglife = np.log(life)
    lograte = np.log(d / life)
    share = r_ / np.maximum(d, 1.0)
    unspent = r_ == d
    middle, mega = (d >= 10) & (d < 1000), d >= MEGA
    for r in USED_ROLES:
        role = ROLES[r]
        m = roles == r
        g, a = local[m], amounts[m].astype(np.float64)

        def put(name, weights=None):
            agg[f"{role}_{name}"][graphs] = np.bincount(g, weights=weights, minlength=n)

        put("count")
        put("value", a)
        put("logd_sum", logd[m])
        put("service", service[m])
        put("service_value", a * service[m])
        put("one_shot", one_shot[m])
        put("logage_sum", logage[m])
        put("lograte_sum", lograte[m])
        put("loglife_sum", loglife[m])
        put("share_sum", share[m])
        put("unspent_sum", unspent[m])
        put("middle_sum", middle[m])
        put("mega_sum", mega[m])
        put("logd_sq_sum", logd[m] ** 2)
        put("logd_value", a * logd[m])
        for name, values, op in (("logd_max", logd, np.maximum), ("lograte_max", lograte, np.maximum),
                                 ("logd_min", logd, np.minimum)):
            extreme = np.full(n, AGG_INIT[name])
            op.at(extreme, g, values[m])
            agg[f"{role}_{name}"][graphs] = extreme
    return int(unseen.sum())


def _v7_module(name):
    return importlib.import_module(name)


def exact_feature_tables(agg):
    """``({column: values} exact v4a, {column: values} exact v5a)`` from the aggregates, with the published
    functions (ablation_chain_degree.degree_features, ablation_chain_asof.asof_features,
    ablation_chain_shape.shape_features)."""
    pin_dev_packages()
    from models.tabular.features import CHAIN_ACTIVITY, CHAIN_ASOF, CHAIN_DEGREE

    degree_features = _v7_module("ablation_chain_degree").degree_features
    asof_features = _v7_module("ablation_chain_asof").asof_features
    shape_features = _v7_module("ablation_chain_shape").shape_features
    groups = shape_features(agg)  # reads "<role>_<name>_sum", "_lograte_max", "_logd_min", "_logd_value"
    v4a = asof_features(agg)
    v5a = {**degree_features(agg), **groups["rate"], **groups["life"], **groups["recv"]}
    return ({c: v4a[c] for c in CHAIN_ASOF}, {c: v5a[c] for c in CHAIN_DEGREE + CHAIN_ACTIVITY})


# --- inputs -------------------------------------------------------------------------------------------

class NodeIndex:
    """The v8 mapping: graph stems, node offsets and per-node target rows (int32, -1 = none)."""

    def __init__(self, stems, offsets, index):
        self.stems, self.offsets, self.index = list(stems), np.asarray(offsets, np.int64), np.asarray(index, np.int32)

    @classmethod
    def load(cls, directory=NODE_INDEX_DIR):  # pragma: no cover - data drive
        from build_node_chain_features import chunk_files

        files = chunk_files(directory)
        total = sum(int(np.load(f)["offsets"][-1]) for f in files)  # preallocate: no concatenate peak
        index = np.empty(total, np.int32)
        stems, offsets, position = [], [0], 0
        for path in files:
            z = np.load(path)
            part = z["index"]
            stems.extend(z["stems"].tolist())
            offsets.extend((z["offsets"][1:] + position).tolist())
            index[position:position + len(part)] = part
            position += len(part)
            log.info("node index %s: %d graphs", os.path.basename(path), len(z["stems"]))
        return cls(stems, offsets, index)


class CounterpartyRows:
    """v7_counterparties rows of the used roles: target row k (int32), role, amount (float32), per graph."""

    def __init__(self, stems, offsets, k, role, amount):
        self.stems, self.offsets = list(stems), np.asarray(offsets, np.int64)
        self.k, self.role, self.amount = np.asarray(k, np.int32), np.asarray(role, np.uint8), np.asarray(amount, np.float32)

    @classmethod
    def load(cls, targets, directory=COUNTERPARTY_DIR):  # pragma: no cover - data drive
        files = [p for p in sorted(glob.glob(f"{directory}/*.npz")) if ".tmp." not in p]
        total = sum(int(np.load(f)["offsets"][-1]) for f in files)  # upper bound (all roles); untouched pages stay free
        ks, roles, amounts = np.empty(total, np.int32), np.empty(total, np.uint8), np.empty(total, np.float32)
        targets = np.asarray(targets)  # in RAM for the searchsorted (1.25 GB)
        stems, offsets, position = [], [0], 0
        for path in files:
            z = np.load(path)
            role = z["role"]
            keep = np.isin(role, USED_ROLES)
            kept_before = np.concatenate([[0], np.cumsum(keep, dtype=np.int64)])
            counts = kept_before[z["offsets"][1:]] - kept_before[z["offsets"][:-1]]
            h = z["hash"][keep]
            k = np.searchsorted(targets, h)
            if len(h) and not (targets[np.minimum(k, len(targets) - 1)] == h).all():
                raise ValueError(f"{path}: counterparties missing from targets.npy")
            n = len(h)
            stems.extend(z["stems"].tolist())
            offsets.extend((np.cumsum(counts) + position).tolist())
            ks[position:position + n] = k
            roles[position:position + n] = role[keep]
            amounts[position:position + n] = z["amount"][keep]
            position += n
            log.info("counterparties %s: %d graphs, %d used rows", os.path.basename(path), len(z["stems"]), n)
        return cls(stems, offsets, ks[:position], roles[:position], amounts[:position])


# --- the pass -------------------------------------------------------------------------------------------

class ExactPass:
    """Answers graphs while the blocks are applied in order (everything in RAM)."""

    def __init__(self, n_targets, nodes, rows, heights, end=END, limit_stems=None):
        self.counters = Counters(n_targets)
        self.nodes, self.rows = nodes, rows
        self.end = end
        self.full = limit_stems is None  # a full pass reads every block to ``end`` (end checks need the tip)
        self.node_out = np.zeros((len(nodes.index), 4), dtype=np.float16)
        self.agg = new_aggregates(len(rows.stems))
        self.unseen_nodes = np.zeros(len(nodes.stems), np.int64)
        self.unseen_rows = np.zeros(len(rows.stems), np.int64)

        def schedule(stems):
            h = np.array([heights.get(s, (np.nan, HEIGHT_UNKNOWN))[0] for s in stems], dtype=np.float64)
            src = np.array([heights.get(s, (np.nan, HEIGHT_UNKNOWN))[1] for s in stems], dtype=np.uint8)
            src[np.isnan(h)] = HEIGHT_UNKNOWN
            h = np.where(np.isnan(h), END, h)
            active = np.ones(len(stems), bool)
            if limit_stems is not None:
                active = np.array([s in limit_stems for s in stems])
            order = np.flatnonzero(active)[np.argsort(h[active], kind="stable")]
            return h.astype(np.int64), src, order

        self.node_h, self.node_src, self.node_order = schedule(nodes.stems)
        self.row_h, self.row_src, self.row_order = schedule(rows.stems)
        missing = set(nodes.stems) ^ set(rows.stems)
        if missing:
            raise ValueError(f"{len(missing)} graphs are in only one of node index / counterparty rows")
        self.node_ptr = self.row_ptr = 0
        self.next_height = 0

    def stop_height(self):
        """Last block to read: ``end`` for a full pass, else the highest height an active graph needs."""
        if self.full:
            return self.end
        tops = [int(self.node_h[self.node_order].max()) if len(self.node_order) else 0,
                int(self.row_h[self.row_order].max()) if len(self.row_order) else 0]
        return min(max(tops), self.end)

    def _answer_nodes(self, graphs):
        starts, stops = self.nodes.offsets[graphs], self.nodes.offsets[graphs + 1]
        rows = np.concatenate([np.arange(a, b) for a, b in zip(starts, stops)]) if len(graphs) else np.zeros(0, np.int64)
        c = self.counters
        values, _ = node_values(self.nodes.index[rows], c.tx, c.recv, c.first, c.last)
        self.node_out[rows] = values.astype(np.float16)
        sizes = stops - starts
        local = np.repeat(np.arange(len(graphs)), sizes)
        idx = self.nodes.index[rows]
        unseen = (idx >= 0) & (c.tx[np.where(idx >= 0, idx, 0)] == 0)
        self.unseen_nodes[graphs] = np.bincount(local[unseen], minlength=len(graphs))

    def _answer_rows(self, graphs):
        starts, stops = self.rows.offsets[graphs], self.rows.offsets[graphs + 1]
        rows = np.concatenate([np.arange(a, b) for a, b in zip(starts, stops)]) if len(graphs) else np.zeros(0, np.int64)
        local = np.repeat(np.arange(len(graphs)), stops - starts)
        c = self.counters
        k = self.rows.k[rows]
        h_rows = self.row_h[graphs][local].astype(np.float64)
        aggregate_rows(self.agg, graphs, local, k, self.rows.role[rows], self.rows.amount[rows], h_rows,
                       c.tx, c.recv, c.first, c.last)
        unseen = c.tx[k] == 0
        self.unseen_rows[graphs] = np.bincount(local[unseen], minlength=len(graphs))

    def answer_through(self, height):
        """Answer every active graph whose height is <= ``height`` (counters hold blocks 0..height)."""
        stop = self.node_ptr
        while stop < len(self.node_order) and self.node_h[self.node_order[stop]] <= height:
            stop += 1
        if stop > self.node_ptr:
            self._answer_nodes(self.node_order[self.node_ptr:stop])
            self.node_ptr = stop
        stop = self.row_ptr
        while stop < len(self.row_order) and self.row_h[self.row_order[stop]] <= height:
            stop += 1
        if stop > self.row_ptr:
            self._answer_rows(self.row_order[self.row_ptr:stop])
            self.row_ptr = stop

    def apply(self, result):
        height = result[0]
        if height != self.next_height:
            raise RuntimeError(f"block {height} arrived, expected {self.next_height}: blocks must come in order")
        self.counters.apply(*result)
        self.next_height = height + 1
        self.answer_through(height)

    def done(self):
        return self.node_ptr == len(self.node_order) and self.row_ptr == len(self.row_order)

    # checkpoint ------------------------------------------------------------------------------------
    def state(self):
        return {**{f"c_{k}": v for k, v in self.counters.arrays().items()}, "node_out": self.node_out,
                **{f"a_{k}": v for k, v in self.agg.items()}, "unseen_nodes": self.unseen_nodes,
                "unseen_rows": self.unseen_rows,
                "pointers": np.array([self.node_ptr, self.row_ptr, self.next_height], np.int64)}

    def load_state(self, z):
        for key in ("tx", "recv", "first", "last"):
            setattr(self.counters, key, z[f"c_{key}"])
        self.node_out = z["node_out"]
        keys = z.files if hasattr(z, "files") else list(z)
        self.agg = {k[2:]: z[k] for k in keys if k.startswith("a_")}  # npz: fresh arrays
        self.unseen_nodes, self.unseen_rows = z["unseen_nodes"], z["unseen_rows"]
        self.node_ptr, self.row_ptr, self.next_height = (int(v) for v in z["pointers"])


def run_pass(exact, source, checkpoint=None, checkpoint_seconds=1800, progress_every=10000):
    """Feed blocks ``exact.next_height .. exact.stop_height()`` from ``source(start, stop)`` into ``exact``."""
    start, stop = exact.next_height, exact.stop_height()
    started = last_save = time.monotonic()
    if start <= stop:
        for result in source(start, stop):
            exact.apply(result)
            height = result[0]
            now = time.monotonic()
            if checkpoint is not None and now - last_save >= checkpoint_seconds:
                checkpoint(exact)
                last_save = now
            if (height + 1) % progress_every == 0 or height == stop:
                rate = (height + 1 - start) / max(now - started, 1e-9)
                log.info("height %d/%d (%.0f blocks/s, ~%.0f min left) | answered %d/%d node graphs, %d/%d row graphs",
                         height, stop, rate, (stop - height) / max(rate, 1e-9) / 60, exact.node_ptr,
                         len(exact.node_order), exact.row_ptr, len(exact.row_order))
    exact.answer_through(stop)  # graphs at heights after the last block read (none expected)
    if not exact.done():
        raise RuntimeError("some graphs were not answered")
    return time.monotonic() - started


# --- outputs ------------------------------------------------------------------------------------------

def _refuse_existing(paths):
    existing = [str(p) for p in paths if Path(p).exists()]
    if existing:
        raise FileExistsError(f"{existing} exist; exact as-of tables are never overwritten")


def write_outputs(exact, out_dir):
    from models.tabular.features import CHAIN_ACTIVITY, CHAIN_ASOF, CHAIN_DEGREE

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    targets = [out / NODE_TABLE, out / NODE_INDEX, out / ASOF_TABLE, out / ACTIVITY_TABLE, out / HEIGHTS]
    _refuse_existing(targets)
    tmp = out / (NODE_TABLE + ".tmp")
    table = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=exact.node_out.shape)
    step = 50_000_000
    for i in range(0, len(exact.node_out), step):
        table[i:i + step] = exact.node_out[i:i + step]
    table.flush()
    del table
    os.replace(tmp, out / NODE_TABLE)
    nodes = exact.nodes
    np.savez(out / ("tmp_" + NODE_INDEX), stems=np.array(nodes.stems), offsets=nodes.offsets,
             columns=np.array(["logd", "lograte", "loglife", "recv_share"]), height=exact.node_h,
             height_source=exact.node_src, unseen=exact.unseen_nodes)
    os.replace(out / ("tmp_" + NODE_INDEX), out / NODE_INDEX)
    v4a, v5a = exact_feature_tables(exact.agg)
    for name, feats, columns in ((ASOF_TABLE, v4a, CHAIN_ASOF), (ACTIVITY_TABLE, v5a, CHAIN_DEGREE + CHAIN_ACTIVITY)):
        values = np.stack([feats[c] for c in columns], axis=1).astype(np.float32)
        tmp = out / ("tmp_" + name)
        np.savez(tmp, addresses=np.array(exact.rows.stems), names=np.array(columns), values=values)
        os.replace(tmp, out / name)
    np.savez(out / ("tmp_" + HEIGHTS), stems=np.array(exact.rows.stems), heights=exact.row_h, source=exact.row_src,
             unseen_rows=exact.unseen_rows)
    os.replace(out / ("tmp_" + HEIGHTS), out / HEIGHTS)
    return [str(p) for p in targets]


def end_checks(exact, degree_path=f"{DEGREE_DIR}/degree.npz", span_path=f"{SPAN_DIR}/span.npz",
               tip_index=f"{CHAIN_FEATURES}/node_chain_v1_index.npz"):
    """Final counters == tip tables; node index == node_chain_v1 index (full pass only)."""
    c = exact.counters
    out = {}
    degree, span = np.load(degree_path), np.load(span_path)
    out["tx_equal"] = bool(np.array_equal(c.tx, degree["tx"]))
    out["recv_equal"] = bool(np.array_equal(c.recv, degree["recv"]))
    out["first_equal"] = bool(np.array_equal(c.first, span["first"]))
    out["last_equal"] = bool(np.array_equal(c.last, span["last"]))
    tip = np.load(tip_index)
    out["index_stems_equal"] = tip["stems"].tolist() == exact.nodes.stems
    out["index_offsets_equal"] = bool(np.array_equal(tip["offsets"], exact.nodes.offsets))
    out["passed"] = all(out.values())
    return out


def summary(exact):
    known = exact.node_src != HEIGHT_UNKNOWN
    return {"node_graphs": len(exact.nodes.stems), "nodes": int(len(exact.nodes.index)),
            "row_graphs": len(exact.rows.stems), "rows": int(len(exact.rows.k)),
            "height_source": {"exact": int((exact.node_src == HEIGHT_EXACT).sum()),
                              "monotone_fallback": int((exact.node_src == HEIGHT_MONOTONE).sum()),
                              "unknown_tip": int((~known).sum())},
            "unseen_nodes": int(exact.unseen_nodes.sum()), "unseen_rows": int(exact.unseen_rows.sum()),
            "graphs_with_unseen_nodes": int((exact.unseen_nodes > 0).sum())}


# --- feature export (exact trees train from it, C17) ---------------------------------------------------

FEATURES_DIR = "/mnt/mydrive/validation-model/paper_run/features"
EXACT_SETS = (("v4a_exact", ASOF_TABLE), ("v5a_exact", ACTIVITY_TABLE))


def export_features(exact_dir=OUT_DIR, features_dir=FEATURES_DIR, splits=("train", "valid", "test")):
    """Write ``<features_dir>/<set>_<split>.npz`` for v4a_exact / v5a_exact in the layout of W1's export
    (evaluation/graph_meta.py _save: names, columns, raw_labels, X float64): the exported v3 matrix of the
    split with the exact chain columns appended, i.e. exactly what to_matrix(v3 rows + chain_rows) gives.
    Reads only the small exported v3 files and the two exact tables (CPU, seconds). Never overwrites."""
    pin_dev_packages()
    from models.tabular.features import CHAIN_TABLES, VISIBLE_V3, feature_columns

    features_dir = Path(features_dir)
    targets = [features_dir / f"{name}_{split}.npz" for name, _ in EXACT_SETS for split in splits]
    _refuse_existing(targets)
    tables = {}
    for name, file in EXACT_SETS:
        z = np.load(Path(exact_dir) / file, allow_pickle=False)
        columns = CHAIN_TABLES[name][1]
        stored = z["names"].tolist()
        if any(c not in stored for c in columns):
            raise ValueError(f"{file} lacks columns {[c for c in columns if c not in stored]}")
        tables[name] = ({a: i for i, a in enumerate(z["addresses"].tolist())},
                        z["values"][:, [stored.index(c) for c in columns]], columns)
    written = []
    for split in splits:
        v3 = np.load(features_dir / f"v3_{split}.npz", allow_pickle=False)
        if v3["columns"].tolist() != list(VISIBLE_V3):
            raise ValueError(f"v3_{split}.npz columns differ from VISIBLE_V3")
        names = v3["names"].tolist()
        for name, _ in EXACT_SETS:
            position, values, columns = tables[name]
            missing = [n for n in names if n not in position]
            if missing:
                raise KeyError(f"{len(missing)} {split} graphs (e.g. {missing[0]}) are not in the {name} table")
            extra = values[[position[n] for n in names]].astype(np.float64)  # as chain_rows: float32 -> float64
            x = np.hstack([np.asarray(v3["X"], dtype=np.float64), extra])
            all_columns = list(VISIBLE_V3) + list(columns)
            assert all_columns == list(feature_columns(name))
            path = features_dir / f"{name}_{split}.npz"
            tmp = features_dir / f"tmp_{name}_{split}.npz"
            np.savez(tmp, names=np.array(names), columns=np.array(all_columns), raw_labels=v3["raw_labels"], X=x)
            os.replace(tmp, path)
            written.append({"set": name, "split": split, "rows": int(x.shape[0]), "columns": int(x.shape[1]),
                            "nan_share": float(np.isnan(x).mean()) if x.size else 0.0, "path": str(path)})
    return written


# --- validation ---------------------------------------------------------------------------------------

def validate(out_dir, sample=3000, seed=42, tip_dir=CHAIN_FEATURES, span_path=f"{SPAN_DIR}/span.npz",
             degree_path=f"{DEGREE_DIR}/degree.npz", node_index_dir=NODE_INDEX_DIR):  # pragma: no cover - data
    """Sample checks of written outputs against the tip tables (CPU, reads single files)."""
    out = Path(out_dir)
    exact = np.load(out / NODE_TABLE, mmap_mode="r")
    tip = np.load(Path(tip_dir) / "node_chain_v1.npy", mmap_mode="r")
    index = np.load(out / NODE_INDEX)
    span = np.load(span_path)
    last_tip = span["last"]
    nodes = NodeIndex.load(node_index_dir)
    rng = np.random.default_rng(seed)
    graphs = rng.choice(len(index["stems"]), size=min(sample, len(index["stems"])), replace=False)
    report = {"sample": int(len(graphs)), "count_le_tip_violations": 0, "inactive_after_h_graphs": 0,
              "inactive_after_h_mismatch": 0, "rows_checked": 0}
    for g in graphs:
        a, b = int(index["offsets"][g]), int(index["offsets"][g + 1])
        e, t = np.asarray(exact[a:b], np.float32), np.asarray(tip[a:b], np.float32)
        report["rows_checked"] += b - a
        report["count_le_tip_violations"] += int((e[:, 0] > t[:, 0] + 1e-3).sum())
        idx = nodes.index[a:b]
        known = idx >= 0
        if known.any() and (last_tip[idx[known]] <= index["height"][g]).all():
            report["inactive_after_h_graphs"] += 1
            report["inactive_after_h_mismatch"] += int(not np.array_equal(e, t))
    asof = np.load(out / ASOF_TABLE)
    activity = np.load(out / ACTIVITY_TABLE)
    tip_v5 = np.load(Path(tip_dir) / "chain_degree_v2.npz")
    position = {s: i for i, s in enumerate(tip_v5["addresses"].tolist())}
    rows = [position[s] for s in activity["addresses"].tolist()]
    names = tip_v5["names"].tolist()
    cd = [i for i, n in enumerate(activity["names"].tolist()) if n.endswith("_n")]
    report["v5_count_columns_equal_tip"] = bool(np.allclose(
        activity["values"][:, cd], tip_v5["values"][rows][:, [names.index(activity["names"][i]) for i in cd]],
        equal_nan=True))  # counterparty counts per role do not depend on time
    report["asof_nan_share"] = float(np.isnan(asof["values"]).mean())
    report["activity_nan_share"] = float(np.isnan(activity["values"]).mean())
    report["passed"] = (report["count_le_tip_violations"] == 0 and report["inactive_after_h_mismatch"] == 0
                        and report["v5_count_columns_equal_tip"])
    return report


def tip_check(sample=200, seed=42):  # pragma: no cover - data drive
    """Formula parity without a pass: tip counters answered at the tip must reproduce node_chain_v1 and
    chain_degree_v2 for a sample of graphs (validates node_values / aggregate_rows / exact_feature_tables)."""
    from models.tabular.features import CHAIN_ACTIVITY, CHAIN_DEGREE

    targets = np.load(f"{DEGREE_DIR}/targets.npy", mmap_mode="r")
    degree, span = np.load(f"{DEGREE_DIR}/degree.npz"), np.load(f"{SPAN_DIR}/span.npz")
    tx, recv, first, last = degree["tx"], degree["recv"], span["first"], span["last"]
    report = {}
    # nodes: one chunk of the node index
    from build_node_chain_features import chunk_files
    path = chunk_files(NODE_INDEX_DIR)[0]
    z = np.load(path)
    tip = np.load(f"{CHAIN_FEATURES}/node_chain_v1.npy", mmap_mode="r")
    n = int(z["offsets"][min(sample, len(z["stems"]))])
    values, unseen = node_values(z["index"][:n], tx, recv, first, last)
    report["node_rows"] = n
    report["node_equal"] = bool(np.array_equal(values.astype(np.float16), np.asarray(tip[:n])))  # chunk 0 = rows 0..
    # counterparty aggregates: the first chunk of v7_counterparties
    cp = sorted(p for p in glob.glob(f"{COUNTERPARTY_DIR}/*.npz") if ".tmp." not in p)[0]
    z = np.load(cp)
    g_n = min(sample, len(z["stems"]))
    stop = int(z["offsets"][g_n])
    roles = z["role"][:stop]
    keep = np.isin(roles, USED_ROLES)
    gidx = np.repeat(np.arange(g_n), np.diff(z["offsets"][:g_n + 1]))[keep]
    k = np.searchsorted(targets, z["hash"][:stop][keep])
    agg = new_aggregates(g_n)
    aggregate_rows(agg, np.arange(g_n), gidx, k, roles[keep], z["amount"][:stop][keep],
                   np.full(len(k), float(END)), tx, recv, first, last)
    _, v5a = exact_feature_tables(agg)
    tip_v5 = np.load(f"{CHAIN_FEATURES}/chain_degree_v2.npz")
    position = {s: i for i, s in enumerate(tip_v5["addresses"].tolist())}
    rows = [position[s] for s in z["stems"][:g_n].tolist()]
    names = tip_v5["names"].tolist()
    mine = np.stack([v5a[c] for c in CHAIN_DEGREE + CHAIN_ACTIVITY], axis=1).astype(np.float32)
    theirs = tip_v5["values"][rows][:, [names.index(c) for c in CHAIN_DEGREE + CHAIN_ACTIVITY]]
    report["v5_graphs"] = g_n
    report["v5_max_abs_diff"] = float(np.nanmax(np.abs(mine - theirs))) if mine.size else 0.0
    report["v5_nan_pattern_equal"] = bool(np.array_equal(np.isnan(mine), np.isnan(theirs)))
    report["passed"] = report["node_equal"] and report["v5_nan_pattern_equal"] and report["v5_max_abs_diff"] < 1e-4
    return report


# --- CLI ----------------------------------------------------------------------------------------------

def main(argv=None):  # pragma: no cover - data drive / bitcoind
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    group = r.add_mutually_exclusive_group(required=True)
    group.add_argument("--meta", help="graph_meta.npz with graph_id and max_ts (W1 meta pass)")
    group.add_argument("--heights", help="npz with stems, heights[, source]")
    r.add_argument("--out", default=OUT_DIR)
    r.add_argument("--rest", default=REST)
    r.add_argument("--workers", type=int, default=10)
    r.add_argument("--end", type=int, default=END)
    r.add_argument("--limit", type=int, default=0, help="dry run on the N graphs with the lowest heights")
    r.add_argument("--checkpoint-minutes", type=float, default=30.0)
    t = sub.add_parser("timing")
    t.add_argument("--start", type=int, default=900_000)
    t.add_argument("--count", type=int, default=500)
    t.add_argument("--rest", default=REST)
    t.add_argument("--workers", type=int, default=10)
    sub.add_parser("tip-check")
    x = sub.add_parser("export-features")
    x.add_argument("--out", default=OUT_DIR, help="directory of the exact tables")
    x.add_argument("--features-dir", default=FEATURES_DIR)
    v = sub.add_parser("validate")
    v.add_argument("--out", default=OUT_DIR)
    v.add_argument("--sample", type=int, default=3000)
    args = parser.parse_args(argv)
    pin_dev_packages()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    targets_path = Path(DEGREE_DIR) / "targets.npy"

    if args.command == "tip-check":
        report = tip_check()
        print(json.dumps(report, indent=1))
        return 0 if report["passed"] else 1
    if args.command == "export-features":
        written = export_features(args.out, args.features_dir)
        print(json.dumps(written, indent=1))
        return 0
    if args.command == "validate":
        report = validate(args.out, args.sample)
        Path(args.out, "validate_report.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report, indent=1))
        return 0 if report["passed"] else 1
    if args.command == "timing":
        targets = np.load(targets_path, mmap_mode="r")
        started, blocks, hits = time.monotonic(), 0, 0
        for result in rest_source(args.rest, targets_path, args.workers)(args.start, args.start + args.count - 1):
            blocks += 1
            hits += int(result[2].sum())
        seconds = time.monotonic() - started
        print(json.dumps({"start": args.start, "blocks": blocks, "seconds": round(seconds, 1),
                          "blocks_per_s": round(blocks / seconds, 1), "target_hits_per_block": round(hits / max(blocks, 1)),
                          "targets": int(len(targets))}, indent=1))
        return 0

    out = Path(args.out)
    if args.limit:
        out = out / time.strftime("dryrun_%Y%m%d_%H%M%S")
    else:
        _refuse_existing([out / NODE_TABLE, out / NODE_INDEX, out / ASOF_TABLE, out / ACTIVITY_TABLE])
    out.mkdir(parents=True, exist_ok=True)
    heights = heights_from_meta(args.meta) if args.meta else heights_from_file(args.heights)
    targets = np.load(targets_path, mmap_mode="r")
    nodes = NodeIndex.load()
    rows = CounterpartyRows.load(targets)
    limit = None
    if args.limit:
        ordered = sorted((h for h in heights.items() if not np.isnan(h[1][0])), key=lambda item: item[1][0])
        limit = {s for s, _ in ordered[:args.limit]}
    exact = ExactPass(len(targets), nodes, rows, heights, end=args.end, limit_stems=limit)
    params = json.dumps({"end": args.end, "limit": args.limit, "graphs": len(nodes.stems), "rows": int(len(rows.k))})
    ckpt_dir = out / "checkpoint"
    ckpt = ckpt_dir / "state.npz"
    if ckpt.exists():
        z = np.load(ckpt)
        if str(z["params"]) != params:
            raise ValueError(f"{ckpt} was made with other settings; move it away first")
        exact.load_state(z)
        log.info("resuming at height %d", exact.next_height)

    def checkpoint(state):
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        tmp = ckpt_dir / "state.tmp.npz"
        np.savez(tmp, params=params, **state.state())
        os.replace(tmp, ckpt)
        log.info("checkpoint at height %d", state.next_height)

    seconds = run_pass(exact, rest_source(args.rest, targets_path, args.workers), checkpoint,
                       checkpoint_seconds=args.checkpoint_minutes * 60)
    report = {"seconds": round(seconds, 1), "stop_height": exact.stop_height(), "dry_run": bool(args.limit),
              **summary(exact)}
    written = write_outputs(exact, out)
    report["written"] = written
    if not args.limit and args.end == END:
        del exact.node_out
        report["end_checks"] = end_checks(exact)
    Path(out, "pass_report.json").write_text(json.dumps(report, indent=1))
    log.info("done: %s", json.dumps(report))
    if ckpt.exists() and (not args.limit) and report.get("end_checks", {}).get("passed"):
        os.replace(ckpt, ckpt_dir / "state.done.npz")  # kept (no deletion); can be removed by hand
    return 0 if report.get("end_checks", {"passed": True})["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

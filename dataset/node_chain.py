"""Per-node chain statistics for cached records (node feature mode ``typed_chain``).

A record keeps no node ids, so the chain-wide statistics of its address nodes come from a table
built once per split (``data/models/v8/node_chain_index.py`` names the nodes,
``data/models/v8/build_node_chain_features.py`` writes the table):

    <split root>/chain_features/node_chain_v1.npy        float16 [all nodes, len(NODE_CHAIN_COLUMNS)]
    <split root>/chain_features/node_chain_v1_index.npz  stems, offsets (node range per graph)

Rows follow the node order of the record that training loads (after the fanout sample and the
split's pruning). Transaction nodes, the labeled address and unknown addresses hold zeros. The
labeled address gets no statistics on purpose: whether it occurs in the table depends on which
graphs the dataset sampled, which would leak the label.
Columns (all counted on the whole chain up to the dataset's end block):
    logd        log1p(transactions the address appears in)
    lograte     log(transactions per block of its lifetime)
    loglife     log(lifetime in blocks, first to last appearance)
    recv_share  share of its transactions in which it receives

``dataset.node_chain_table`` (hyperparams) is either a file name (as before) or a dict
``{"table": <file name or absolute path, null = node_chain_v1.npy>, "transform": <spec or list of specs>}``.
A transform changes the rows of the nodes that have statistics (``logd > 0``: an address seen on the chain
has at least one transaction, so logd >= log 2; transaction nodes, the labeled address and unknown
addresses hold zeros and are never touched). Every transform is a deterministic function of the graph's
stem and its own rows, so train, validation and test get the same treatment whatever the loading order:

    {"kind": "mean_replace", "columns": ["lograte", "recv_share"], "means_from": "train"}
        the columns are set to fixed means. ``means``: {column: value}; or ``means_file``: a JSON
        {column: value}; or ``means_from``: "train" | "all", read from
        ``<means_dir>/<table stem>_means_<means_from>.json`` (``means_dir`` default ``MEANS_DIR``),
        written by data/models/paper/asof/node_chain_means.py. A missing file is an error.
    {"kind": "shuffle_within_graph", "seed": 42}
        the rows of the nodes with statistics are permuted within the graph, with a permutation drawn
        from ``crc32("<seed>:<stem>")`` (one fixed permutation per graph, the same in every epoch).

No transform (a plain file name, or a dict without "transform") returns the table rows unchanged.
"""

import json
import zlib
from pathlib import Path

import numpy as np
import torch

NODE_CHAIN_COLUMNS = ("logd", "lograte", "loglife", "recv_share")
NODE_CHAIN_TABLE = "node_chain_v1.npy"
NODE_CHAIN_INDEX = "node_chain_v1_index.npz"
# Means for the mean_replace transform (node_chain_means.py writes them here; never inside chain_features).
MEANS_DIR = "/mnt/mydrive/validation-model/paper_run/asof/means"
TRANSFORM_KINDS = ("mean_replace", "shuffle_within_graph")


def node_chain_index_name(table):
    """Index file name of the node chain table ``table`` (``x.npy`` -> ``x_index.npz``)."""
    return Path(table).stem + "_index.npz"


def node_chain_dir(base_dir):
    """``chain_features`` directory of the split that ``base_dir`` (``<split root>/<part>``) belongs to."""
    return Path(base_dir).resolve().parent / "chain_features"


def table_spec(table):
    """``(file name or path, [transform specs])`` of a ``dataset.node_chain_table`` value (str, dict or None)."""
    if table is None or isinstance(table, (str, Path)):
        return (str(table) if table is not None else None), []
    if not isinstance(table, dict):
        raise TypeError(f"node_chain_table must be a file name or a dict, not {type(table).__name__}")
    unknown = set(table) - {"table", "transform"}
    if unknown:
        raise ValueError(f"node_chain_table: unknown keys {sorted(unknown)}")
    transforms = table.get("transform") or []
    if isinstance(transforms, dict):
        transforms = [transforms]
    for spec in transforms:
        if spec.get("kind") not in TRANSFORM_KINDS:
            raise ValueError(f"node_chain_table transform kind must be one of {TRANSFORM_KINDS}, got {spec.get('kind')!r}")
    return table.get("table"), list(transforms)


def table_paths(base_dir, table=None):
    """``(table path, index path)``. A plain name lives in the split's ``chain_features``; an absolute path
    is used as is. The index is ``<table stem>_index.npz`` next to the table."""
    path = node_chain_dir(base_dir) / (table or NODE_CHAIN_TABLE)  # an absolute ``table`` replaces the directory
    return path, path.with_name(node_chain_index_name(path.name))


def means_path(table_path, means_from, means_dir=MEANS_DIR):
    return Path(means_dir) / f"{Path(table_path).stem}_means_{means_from}.json"


def resolve_means(spec, table_path):
    """``{column: mean}`` of a mean_replace spec (explicit, from a file, or from the stored train/all means)."""
    columns = list(spec.get("columns") or [])
    if not columns or any(c not in NODE_CHAIN_COLUMNS for c in columns):
        raise ValueError(f"mean_replace needs columns from {NODE_CHAIN_COLUMNS}, got {columns}")
    if "means" in spec:
        means = dict(spec["means"])
    else:
        if "means_file" in spec:
            path = Path(spec["means_file"])
        elif spec.get("means_from") in ("train", "all"):
            path = means_path(table_path, spec["means_from"], spec.get("means_dir", MEANS_DIR))
        else:
            raise ValueError("mean_replace needs 'means', 'means_file' or 'means_from' ('train' | 'all')")
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; write it with data/models/paper/asof/node_chain_means.py")
        stored = json.loads(path.read_text())
        means = stored.get("means", stored)
    missing = [c for c in columns if c not in means]
    if missing:
        raise KeyError(f"mean_replace: no mean for {missing}")
    return {c: float(means[c]) for c in columns}


def has_statistics(values):
    """Rows that hold statistics (an address seen on the chain has logd >= log 2)."""
    return values[:, NODE_CHAIN_COLUMNS.index("logd")] > 0


def apply_transforms(values, transforms, stem):
    """``values``: float32 ``[nodes, columns]`` rows of one graph (a new array is returned)."""
    if not transforms:
        return values
    out = np.array(values, dtype=np.float32, copy=True)
    for spec in transforms:
        has = has_statistics(out)
        if spec["kind"] == "mean_replace":
            for column, mean in spec["_means"].items():
                out[has, NODE_CHAIN_COLUMNS.index(column)] = mean
        elif spec["kind"] == "shuffle_within_graph":
            rows = np.flatnonzero(has)
            if len(rows) > 1:
                rng = np.random.default_rng(zlib.crc32(f"{int(spec.get('seed', 42))}:{stem}".encode()))
                out[rows] = out[rows[rng.permutation(len(rows))]]
    return out


class NodeChainStore:
    """Rows of the node chain table for the graphs ``stems`` (in that order), read lazily through a memmap."""

    def __init__(self, base_dir, stems, table=None, transform=None):
        """``table``: file name (in chain_features) or absolute path of another table of the same layout
        (default ``NODE_CHAIN_TABLE``), e.g. the statistics as of each graph's own time, or a dict
        ``{"table": ..., "transform": ...}`` (module docstring); its index is ``<table stem>_index.npz`` next
        to it. ``transform``: further transform specs applied after the dict's own."""
        name, transforms = table_spec(table)
        if transform:
            transforms += [transform] if isinstance(transform, dict) else list(transform)
            table_spec({"transform": transforms})  # validates the kinds
        self.path, index_path = table_paths(base_dir, name)
        if not self.path.exists() or not index_path.exists():
            raise FileNotFoundError(f"node_features 'typed_chain' needs {self.path} and {index_path}; build them "
                                    "with data/models/v8/build_node_chain_features.py")
        self.transforms = []
        for spec in transforms:
            spec = dict(spec)
            if spec["kind"] == "mean_replace":
                spec["_means"] = resolve_means(spec, self.path)
            self.transforms.append(spec)
        index = np.load(index_path, allow_pickle=False)
        position = {stem: i for i, stem in enumerate(index["stems"].tolist())}
        missing = [stem for stem in stems if stem not in position]
        if missing:
            raise KeyError(f"{len(missing)} graphs (e.g. {missing[0]}) are not in {index_path}")
        rows = np.array([position[stem] for stem in stems], dtype=np.int64)
        offsets = index["offsets"]
        self.start = offsets[rows] if len(rows) else np.zeros(0, dtype=np.int64)
        self.stop = offsets[rows + 1] if len(rows) else np.zeros(0, dtype=np.int64)
        self.stems = list(stems) if self.transforms else None  # the shuffle seed; not needed otherwise
        self._table = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_table"] = None  # every DataLoader worker opens its own memmap
        return state

    def num_nodes(self, idx):
        return int(self.stop[idx] - self.start[idx])

    def rows(self, idx):
        """``[nodes of graph idx, len(NODE_CHAIN_COLUMNS)]`` float tensor."""
        if self._table is None:
            self._table = np.load(self.path, mmap_mode="r")
            if self._table.ndim != 2 or self._table.shape[1] != len(NODE_CHAIN_COLUMNS):
                raise ValueError(f"{self.path} has shape {self._table.shape}, expected [nodes, {len(NODE_CHAIN_COLUMNS)}]")
        values = np.asarray(self._table[self.start[idx]:self.stop[idx]], dtype=np.float32)
        if self.transforms:
            values = apply_transforms(values, self.transforms, self.stems[idx])
        return torch.from_numpy(values)

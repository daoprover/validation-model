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
"""

from pathlib import Path

import numpy as np
import torch

NODE_CHAIN_COLUMNS = ("logd", "lograte", "loglife", "recv_share")
NODE_CHAIN_TABLE = "node_chain_v1.npy"
NODE_CHAIN_INDEX = "node_chain_v1_index.npz"


def node_chain_index_name(table):
    """Index file name of the node chain table ``table`` (``x.npy`` -> ``x_index.npz``)."""
    return Path(table).stem + "_index.npz"


def node_chain_dir(base_dir):
    """``chain_features`` directory of the split that ``base_dir`` (``<split root>/<part>``) belongs to."""
    return Path(base_dir).resolve().parent / "chain_features"


class NodeChainStore:
    """Rows of the node chain table for the graphs ``stems`` (in that order), read lazily through a memmap."""

    def __init__(self, base_dir, stems, table=None):
        """``table``: file name of another table of the same layout (default ``NODE_CHAIN_TABLE``), e.g. the
        statistics as of each graph's own time; its index is ``<table stem>_index.npz``."""
        directory = node_chain_dir(base_dir)
        self.path = directory / (table or NODE_CHAIN_TABLE)
        index_path = directory / node_chain_index_name(table or NODE_CHAIN_TABLE)
        if not self.path.exists() or not index_path.exists():
            raise FileNotFoundError(f"node_features 'typed_chain' needs {self.path} and {index_path}; build them "
                                    "with data/models/v8/build_node_chain_features.py")
        index = np.load(index_path, allow_pickle=False)
        position = {stem: i for i, stem in enumerate(index["stems"].tolist())}
        missing = [stem for stem in stems if stem not in position]
        if missing:
            raise KeyError(f"{len(missing)} graphs (e.g. {missing[0]}) are not in {index_path}")
        rows = np.array([position[stem] for stem in stems], dtype=np.int64)
        offsets = index["offsets"]
        self.start = offsets[rows] if len(rows) else np.zeros(0, dtype=np.int64)
        self.stop = offsets[rows + 1] if len(rows) else np.zeros(0, dtype=np.int64)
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
        return torch.from_numpy(values)

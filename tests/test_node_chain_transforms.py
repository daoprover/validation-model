"""Node-table transforms of dataset/node_chain.py (paper run C11 / W2.2): mean_replace, shuffle_within_graph."""

import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dataset.node_chain import (NODE_CHAIN_COLUMNS, NODE_CHAIN_INDEX, NODE_CHAIN_TABLE, NodeChainStore,
                                node_chain_index_name, table_spec)


class NodeChainTransformTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.part = str(self.root / "split" / "test")
        directory = self.root / "split" / "chain_features"
        directory.mkdir(parents=True)
        rng = np.random.default_rng(0)
        self.stems = ["a", "b", "c"]
        sizes = [12, 1, 6]
        rows, offsets = [], [0]
        for size in sizes:
            block = np.zeros((size, len(NODE_CHAIN_COLUMNS)), dtype=np.float16)
            block[:, 0] = rng.uniform(0.7, 9, size)
            block[:, 1] = rng.uniform(-9, 0, size)
            block[:, 2] = rng.uniform(0, 12, size)
            block[:, 3] = rng.uniform(0, 1, size)
            block[::3] = 0  # transaction / labeled / unknown nodes: no statistics
            rows.append(block)
            offsets.append(offsets[-1] + size)
        self.table = np.concatenate(rows)
        np.save(directory / NODE_CHAIN_TABLE, self.table)
        np.savez(directory / NODE_CHAIN_INDEX, stems=np.array(self.stems), offsets=np.array(offsets, dtype=np.int64))
        self.offsets = offsets
        self.directory = directory

    def tearDown(self):
        self.tmp.cleanup()

    def raw(self, stem):
        i = self.stems.index(stem)
        return self.table[self.offsets[i]:self.offsets[i + 1]].astype(np.float32)

    def test_default_and_empty_dict_are_unchanged(self):
        plain = NodeChainStore(self.part, self.stems)
        same = NodeChainStore(self.part, self.stems, table={"table": None})
        for i, stem in enumerate(self.stems):
            np.testing.assert_array_equal(plain.rows(i).numpy(), self.raw(stem))
            np.testing.assert_array_equal(same.rows(i).numpy(), self.raw(stem))
        self.assertEqual(table_spec("x.npy"), ("x.npy", []))

    def test_mean_replace_explicit_and_from_file(self):
        spec = {"kind": "mean_replace", "columns": ["lograte", "recv_share"], "means": {"lograte": -5.5, "recv_share": 0.57}}
        store = NodeChainStore(self.part, self.stems, table={"transform": spec})
        for i, stem in enumerate(self.stems):
            raw, got = self.raw(stem), store.rows(i).numpy()
            has = raw[:, 0] > 0
            np.testing.assert_array_equal(got[~has], raw[~has])  # nodes without statistics untouched
            np.testing.assert_array_equal(got[has][:, [0, 2]], raw[has][:, [0, 2]])
            self.assertTrue(np.all(got[has, 1] == np.float32(-5.5)) and np.all(got[has, 3] == np.float32(0.57)))
        means_dir = self.root / "means"
        spec_file = {"kind": "mean_replace", "columns": ["logd"], "means_from": "train", "means_dir": str(means_dir)}
        with self.assertRaises(FileNotFoundError):
            NodeChainStore(self.part, self.stems, table={"transform": spec_file})
        means_dir.mkdir()
        (means_dir / "node_chain_v1_means_train.json").write_text(json.dumps({"means": {"logd": 3.25}}))
        store = NodeChainStore(self.part, self.stems, table={"transform": spec_file})
        got = store.rows(0).numpy()
        has = self.raw("a")[:, 0] > 0
        self.assertTrue(np.all(got[has, 0] == np.float32(3.25)))
        with self.assertRaises(ValueError):
            NodeChainStore(self.part, self.stems, table={"transform": {"kind": "mean_replace", "columns": ["nope"], "means": {}}})

    def test_shuffle_is_deterministic_per_stem_and_preserves_rows(self):
        spec = {"kind": "shuffle_within_graph", "seed": 42}
        store = NodeChainStore(self.part, self.stems, table={"transform": spec})
        reordered = NodeChainStore(self.part, list(reversed(self.stems)), table={"transform": spec})
        other_seed = NodeChainStore(self.part, self.stems, table={"transform": {"kind": "shuffle_within_graph", "seed": 7}})
        for i, stem in enumerate(self.stems):
            raw, got = self.raw(stem), store.rows(i).numpy()
            has = raw[:, 0] > 0
            np.testing.assert_array_equal(got[~has], raw[~has])
            np.testing.assert_array_equal(np.sort(got[has], axis=0), np.sort(raw[has], axis=0))
            # the same graph gets the same permutation whatever the split order (train/valid/test, workers)
            np.testing.assert_array_equal(got, reordered.rows(self.stems[::-1].index(stem)).numpy())
            np.testing.assert_array_equal(got, store.rows(i).numpy())  # every epoch
        self.assertFalse(np.array_equal(store.rows(0).numpy(), self.raw("a")))
        self.assertFalse(np.array_equal(store.rows(0).numpy(), other_seed.rows(0).numpy()))
        clone = pickle.loads(pickle.dumps(store))  # DataLoader workers
        np.testing.assert_array_equal(clone.rows(0).numpy(), store.rows(0).numpy())

    def test_chained_transforms_and_bad_kind(self):
        chain = [{"kind": "shuffle_within_graph", "seed": 1},
                 {"kind": "mean_replace", "columns": ["recv_share"], "means": {"recv_share": 0.5}}]
        store = NodeChainStore(self.part, self.stems, table={"transform": chain})
        got = store.rows(0).numpy()
        has = self.raw("a")[:, 0] > 0
        self.assertTrue(np.all(got[has, 3] == 0.5))
        with self.assertRaises(ValueError):
            NodeChainStore(self.part, self.stems, table={"transform": {"kind": "rotate"}})
        with self.assertRaises(ValueError):
            NodeChainStore(self.part, self.stems, table={"tabel": "x.npy"})

    def test_absolute_table_with_index_next_to_it(self):
        other = self.root / "elsewhere"
        other.mkdir()
        np.save(other / "node_chain_exact_v1.npy", self.table * 2)
        np.savez(other / node_chain_index_name("node_chain_exact_v1.npy"), stems=np.array(self.stems),
                 offsets=np.array(self.offsets, dtype=np.int64))
        store = NodeChainStore(self.part, self.stems, table=str(other / "node_chain_exact_v1.npy"))
        np.testing.assert_array_equal(store.rows(2).numpy(), (self.table * 2)[self.offsets[2]:].astype(np.float32))
        from models.gnn.gat.hyperparams import DatasetParams

        spec = {"table": str(other / "node_chain_exact_v1.npy"), "transform": {"kind": "shuffle_within_graph"}}
        self.assertEqual(DatasetParams({"node_chain_table": spec}).node_chain_table, spec)


if __name__ == "__main__":
    unittest.main()

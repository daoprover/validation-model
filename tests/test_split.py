import tempfile
import unittest
from pathlib import Path

from dataset.split import split_dataset

try:
    __import__("networkx")
    networkx_available = True
except ImportError:
    networkx_available = False


@unittest.skipUnless(networkx_available, "networkx is not installed")
class DatasetSplitTests(unittest.TestCase):
    def test_split_is_deterministic_and_non_destructive_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            from utils.graph import GraphHelper

            helper = GraphHelper()
            for index in range(20):
                graph = helper.build_transaction_graph([{
                    "hash": f"tx-{index}",
                    "time": index,
                    "fee": 1,
                    "size": 100,
                    "inputs": [{"prev_out": {"addr": f"sender-{index}", "value": 11}}],
                    "out": [{"addr": f"receiver-{index}", "value": 10}],
                }])
                helper.save_transaction_graph_to_gexf(
                    graph,
                    source / f"{index:02}.gexf",
                    "ransomware" if index % 2 else "white",
                )

            counts = split_dataset(source, root / "output", seed=7)

            self.assertEqual(counts, {"train": 14, "valid": 3, "test": 3})
            self.assertEqual(len(list(source.glob("*.gexf"))), 20)
            output_names = {
                path.relative_to(root / "output").as_posix()
                for path in (root / "output").glob("*/*.gexf")
            }

            # The same graphs spread over two directories give the same split.
            disk_a, disk_b = root / "disk-a", root / "disk-b"
            disk_a.mkdir()
            disk_b.mkdir()
            import shutil
            for index, path in enumerate(sorted(source.glob("*.gexf"))):
                shutil.copy2(path, (disk_a if index % 2 else disk_b) / path.name)
            split_dataset([disk_a, disk_b], root / "two-disk-output", seed=7)
            two_disk_names = {
                path.relative_to(root / "two-disk-output").as_posix()
                for path in (root / "two-disk-output").glob("*/*.gexf")
            }
            self.assertEqual(two_disk_names, output_names)
            shutil.copy2(disk_a / sorted(p.name for p in disk_a.glob("*.gexf"))[0], disk_b)
            with self.assertRaises(ValueError):
                split_dataset([disk_a, disk_b], root / "duplicate-output", seed=7)

            split_dataset(source, root / "second-output", seed=7)
            second_names = {
                path.relative_to(root / "second-output").as_posix()
                for path in (root / "second-output").glob("*/*.gexf")
            }
            self.assertEqual(output_names, second_names)

    def test_missing_label_is_rejected_instead_of_becoming_anomaly(self):
        import networkx as nx

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            graph = nx.DiGraph()
            graph.add_node("transaction:tx", node_type=1)
            nx.write_gexf(graph, source / "unlabeled.gexf")

            with self.assertRaisesRegex(ValueError, "label is missing"):
                split_dataset(source, root / "output")


    def test_streaming_reader_matches_networkx_and_link_mode_matches_copy(self):
        import os

        import networkx as nx

        from dataset.split import read_label_and_transactions
        from utils.graph import GraphHelper

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            helper = GraphHelper()
            for index in range(20):
                graph = helper.build_transaction_graph([
                    {"hash": f"tx-{index}", "time": index, "fee": 1, "size": 100,
                     "inputs": [{"prev_out": {"addr": f"sender-{index}", "value": 11}}],
                     "out": [{"addr": f"receiver-{index}", "value": 10}]},
                    {"hash": f"tx-shared-{index // 4}", "time": index, "fee": 1, "size": 100,
                     "inputs": [{"prev_out": {"addr": f"receiver-{index}", "value": 10}}],
                     "out": [{"addr": "pool", "value": 9}]},
                ])
                helper.save_transaction_graph_to_gexf(graph, source / f"{index:02}.gexf",
                                                      "ransomware" if index % 2 else "white")

            for path in source.glob("*.gexf"):
                graph = nx.read_gexf(path)
                expected = {str(n) for n, a in graph.nodes(data=True) if str(a.get("node_type")) == "1"}
                self.assertEqual(read_label_and_transactions(path), (graph.graph["name"], expected))

            copied = split_dataset(source, root / "copied", seed=3)
            linked = split_dataset(source, root / "linked", seed=3, link=True, workers=2)
            self.assertEqual(copied, linked)
            names = lambda base: sorted(p.relative_to(base).as_posix() for p in base.glob("*/*.gexf"))
            self.assertEqual(names(root / "copied"), names(root / "linked"))
            for path in (root / "linked").glob("*/*.gexf"):
                self.assertEqual(os.stat(path).st_ino, os.stat(source / path.name).st_ino)
            self.assertEqual(len(list(source.glob("*.gexf"))), 20)
            with self.assertRaises(FileExistsError):
                split_dataset(source, root / "linked", seed=3, link=True)

    def test_community_strategy_spreads_a_linked_family_without_leakage(self):
        from dataset.split import read_label_and_transactions
        from utils.graph import GraphHelper

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            helper = GraphHelper()
            # One "family" chain: graph i shares a payout tx with graph i+1, so every
            # family graph is in one connected group that "grouped" cannot split.
            for index in range(60):
                txs = [{"hash": f"own-{index}", "time": index, "fee": 1, "size": 100,
                        "inputs": [{"prev_out": {"addr": f"victim-{index}", "value": 11}}],
                        "out": [{"addr": f"family-{index}", "value": 10}]}]
                if index % 3:  # chain broken every third graph -> several communities
                    txs.append({"hash": f"link-{index}", "time": index, "fee": 1, "size": 100,
                                "inputs": [{"prev_out": {"addr": f"family-{index}", "value": 10}}],
                                "out": [{"addr": "operator", "value": 9}]})
                if index % 3 != 1 and index > 0:
                    txs.append({"hash": f"link-{index - 1}", "time": index, "fee": 1, "size": 100,
                                "inputs": [{"prev_out": {"addr": f"family-{index - 1}", "value": 10}}],
                                "out": [{"addr": "operator", "value": 9}]})
                label = "princetonLocky" if index < 30 else "white"
                helper.save_transaction_graph_to_gexf(helper.build_transaction_graph(txs),
                                                      source / f"{index:02}.gexf", label)

            counts = split_dataset(source, root / "out", seed=5, strategy="community", link=True)

            owners = {}
            for split_name in ("train", "valid", "test"):
                for path in (root / "out" / split_name).glob("*.gexf"):
                    for tx in read_label_and_transactions(path)[1]:
                        owners.setdefault(tx, set()).add(split_name)
            self.assertTrue(all(len(splits) == 1 for splits in owners.values()))
            dropped = (root / "out" / "dropped.txt").read_text().split()
            self.assertEqual(sum(counts.values()) + len(dropped), 60)
            self.assertEqual(len(list(source.glob("*.gexf"))), 60)  # nothing removed from the source
            family_splits = {
                split_name for split_name in ("train", "valid", "test")
                for path in (root / "out" / split_name).glob("*.gexf")
                if read_label_and_transactions(path)[0] == "princetonLocky"
            }
            self.assertGreaterEqual(len(family_splits), 2)

    def test_balanced_split_spreads_large_graphs_and_prunes_train(self):
        from collections import Counter
        from dataset.split import balanced_split, size_bucket

        self.assertEqual([size_bucket(b) for b in (0, 16383, 16384, 65535, 65536, 1 << 30)], [0, 0, 1, 1, 2, 6])
        # 300 large graphs chained into one community through shared payouts, plus 700 small
        # independent graphs: the large ones must reach every split.
        families, sizes, transactions = [], [], []
        for index in range(300):
            families.append("princetonLocky" if index % 2 else "white")
            sizes.append(50_000_000)
            transactions.append({f"own-{index}", f"chain-{index}", f"chain-{index + 1}"})
        for index in range(700):
            families.append("white" if index % 3 else "realcatsBlackmailScam")
            sizes.append(5_000)
            transactions.append({f"small-{index}"})
        transactions.append({"chain-5"})  # a graph made only of a shared transaction
        families.append("white")
        sizes.append(5_000)

        result = balanced_split(families, sizes, transactions, seed=3, max_group=20)
        partition, excluded, prune = result
        large = Counter(partition[i] for i in range(300) if i not in excluded)
        self.assertTrue(all(large[p] >= 20 for p in range(3)), large)
        locky = Counter(partition[i] for i in range(1, 300, 2) if i not in excluded)
        self.assertTrue(all(locky[p] > 0 for p in range(3)), locky)
        self.assertEqual(result, balanced_split(families, sizes, transactions, seed=3, max_group=20))

        owners = {}
        for index, items in enumerate(transactions):
            if index in excluded:
                continue
            for item in items - prune.get(index, set()):
                owners.setdefault(item, set()).add(partition[index])
        self.assertTrue(all(len(splits) == 1 for splits in owners.values()))
        self.assertTrue(all(partition[i] == 0 for i in prune))
        self.assertTrue(all(prune[i] < transactions[i] for i in prune))  # never all of a graph
        self.assertLessEqual(len(excluded), 1)
        if excluded:
            self.assertEqual(excluded, {1000})

    def test_balanced_split_dataset_writes_prune_map_excluded_and_report(self):
        import json
        import pickle

        import numpy as np

        from dataset.graph_cache import graph_key, transaction_key
        from dataset.split import read_label_and_transactions
        from utils.graph import GraphHelper

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            helper = GraphHelper()
            for index in range(40):
                txs = [{"hash": f"own-{index}", "time": index, "fee": 1, "size": 100,
                        "inputs": [{"prev_out": {"addr": f"in-{index}", "value": 11}}],
                        "out": [{"addr": f"out-{index}", "value": 10}]},
                       {"hash": f"pair-{index // 2}", "time": index, "fee": 1, "size": 100,
                        "inputs": [{"prev_out": {"addr": f"out-{index}", "value": 10}}],
                        "out": [{"addr": "hub", "value": 9}]}]
                helper.save_transaction_graph_to_gexf(helper.build_transaction_graph(txs), source / f"{index:02}.gexf",
                                                      "white" if index % 4 else "princetonLocky")
            index = {}
            for path in sorted(source.glob("*.gexf"))[::2]:  # every other graph is cached; its pair is read
                label, transactions = read_label_and_transactions(path)
                index[graph_key(path)] = {"label": label,
                                          "transactions": np.array(sorted(transaction_key(t) for t in transactions),
                                                                   dtype=np.uint64)}
            index_path = root / "index.pkl"
            index_path.write_bytes(pickle.dumps(index))

            out = root / "out"
            counts = split_dataset(source, out, seed=1, strategy="balanced", link=True, max_group=4,
                                   cache_index=index_path)
            self.assertEqual(sum(counts.values()), 40)
            self.assertEqual(len(list(source.glob("*.gexf"))), 40)
            prune = pickle.loads((out / "prune.pkl").read_bytes())
            report = json.loads((out / "split_report.json").read_text())
            self.assertEqual(report["counts"], counts)
            keys = {}
            for split_name in ("train", "valid", "test"):
                for path in (out / split_name).glob("*.gexf"):
                    own = {transaction_key(t) for t in read_label_and_transactions(path)[1]}
                    own -= set(prune.get(path.stem, np.array([], dtype=np.uint64)).tolist())
                    for key in own:
                        keys.setdefault(key, set()).add(split_name)
            self.assertTrue(all(len(splits) == 1 for splits in keys.values()))
            self.assertTrue(all((out / "train" / f"{stem}.gexf").exists() for stem in prune))
            with self.assertRaises(FileExistsError):
                split_dataset(source, out, seed=1, strategy="balanced", link=True, max_group=4)

if __name__ == "__main__":
    unittest.main()

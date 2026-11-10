import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from index.index import Indexer


class FakeGraphHelper:
    saved_labels = []
    existing_label = "white"

    def __init__(self, logger=None):
        self.logger = logger

    fetched_addresses = []

    def get_transactions(self, address, max_transactions=None, page_sleep=0.0):
        self.fetched_addresses.append(address)
        return [{"address": address}]

    def build_transaction_graph(self, transactions):
        return {"transactions": transactions}

    def save_transaction_graph_to_gexf(self, graph, path, label):
        self.saved_labels.append(label)

    def load_transaction_graph_from_gexf(self, path):
        return {"existing": True}, self.existing_label


class IndexerTests(unittest.TestCase):
    def setUp(self):
        FakeGraphHelper.saved_labels = []
        FakeGraphHelper.fetched_addresses = []
        FakeGraphHelper.existing_label = "white"

    @staticmethod
    def write_bitcoin_heist_csv(path, rows):
        # BitcoinHeistData.csv: no header, CRLF line endings, label in column 9.
        with path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file, lineterminator="\r\n")
            for address, label in rows:
                writer.writerow([address, 2016, 1, 0, 1.0, 1, 0, 1, 1e8, label])

    def test_headerless_csv_keeps_first_row_dedupes_and_skips_white(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "heist.csv"
            self.write_bitcoin_heist_csv(csv_path, [
                ("addr-first", "princetonCerber"),
                ("addr-first", "princetonCerber"),
                ("addr-second", "princetonLocky"),
                ("addr-white", "white"),
            ])

            with patch("index.index.GraphHelper", FakeGraphHelper):
                Indexer(logger=unittest.mock.Mock(), sleep_time=0).index_black_addresses(
                    Path(directory) / "graphs", csv_path
                )

        self.assertEqual(FakeGraphHelper.fetched_addresses, ["addr-first", "addr-second"])
        self.assertEqual(FakeGraphHelper.saved_labels, ["princetonCerber", "princetonLocky"])

    def test_read_labeled_addresses_prefers_anomaly_over_white(self):
        from index.index import read_labeled_addresses

        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "heist.csv"
            self.write_bitcoin_heist_csv(csv_path, [
                ("addr-1", "white"),
                ("addr-1", "princetonCerber"),
                ("addr-2", "white"),
            ])
            labels = read_labeled_addresses(csv_path, include_white=True)

        self.assertEqual(labels, {"addr-1": "princetonCerber", "addr-2": "white"})

    def test_white_indexing_skips_excluded_addresses(self):
        class BlockHelper(FakeGraphHelper):
            def get_white_addresses(self, block_id):
                return ["ransom-1", "clean-1", "clean-2"]

        with tempfile.TemporaryDirectory() as directory:
            with patch("index.index.GraphHelper", BlockHelper):
                Indexer(logger=unittest.mock.Mock(), sleep_time=0).index_white(
                    Path(directory) / "graphs",
                    [400000],
                    tx_per_block=10,
                    excluded_addresses={"ransom-1"},
                )

        self.assertEqual(sorted(FakeGraphHelper.fetched_addresses), ["clean-1", "clean-2"])

    def test_csv_labels_are_propagated_to_saved_graphs(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "labels.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(["address", "label"])
                writer.writerow(["address-1", "ransomware"])

            with patch("index.index.GraphHelper", FakeGraphHelper):
                Indexer(logger=unittest.mock.Mock(), sleep_time=0).index_black_addresses(
                    Path(directory) / "graphs", csv_path
                )

        self.assertEqual(FakeGraphHelper.saved_labels, ["ransomware"])

    def test_white_indexing_does_not_downgrade_an_existing_anomaly_label(self):
        FakeGraphHelper.existing_label = "ransomware"
        with tempfile.TemporaryDirectory() as directory:
            graph_directory = Path(directory) / "graphs"
            graph_directory.mkdir()
            graph_path = graph_directory / "address-1.gexf"
            graph_path.write_text("existing", encoding="utf-8")

            indexer = Indexer(logger=unittest.mock.Mock(), sleep_time=0)
            indexer._Indexer__process_address_info(
                graph_directory,
                "address-1",
                FakeGraphHelper(),
                "white",
            )

        self.assertEqual(FakeGraphHelper.saved_labels, [])

    def test_existing_graph_is_relabeled_when_csv_label_is_stronger(self):
        with tempfile.TemporaryDirectory() as directory:
            graph_directory = Path(directory) / "graphs"
            graph_directory.mkdir()
            (graph_directory / "address-1.gexf").write_text("existing", encoding="utf-8")
            csv_path = Path(directory) / "labels.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(["address", "label"])
                writer.writerow(["address-1", "ransomware"])

            with patch("index.index.GraphHelper", FakeGraphHelper):
                Indexer(logger=unittest.mock.Mock(), sleep_time=0).index_black_addresses(
                    graph_directory, csv_path
                )

        self.assertEqual(FakeGraphHelper.saved_labels, ["ransomware"])


if __name__ == "__main__":
    unittest.main()

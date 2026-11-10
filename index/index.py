import time as t
import csv
import random
from pathlib import Path
import sys
import os
import logging

sys.path.insert(1, os.path.join(sys.path[0], ".."))

from utils.graph import GraphHelper

WHITE_LABEL = "white"

# BitcoinHeistData.csv has no header row. Its columns are:
# address, year, day, length, weight, count, looped, neighbors, income, label
BITCOIN_HEIST_ADDRESS_COLUMN = 0
BITCOIN_HEIST_LABEL_COLUMN = 9


def read_labeled_addresses(csv_path, include_white=False, logger=None):
    """Return ``{address: label}`` from a labeled CSV, deduplicated.

    Supports both an ``address,label`` header and the headerless
    BitcoinHeist layout. BitcoinHeist stores one row per address *per day*,
    so the same address appears many times; each address is returned once.
    If an address carries several labels, an anomaly label wins over
    ``white`` and the first anomaly label seen is kept.
    """
    logger = logger or logging.getLogger(__name__)
    with open(csv_path, newline="", encoding="utf-8") as csv_file:
        reader = csv.reader(csv_file)
        first_row = next(reader, None)
        if first_row is None:
            return {}
        normalized = [cell.strip().lower() for cell in first_row]
        if "address" in normalized and "label" in normalized:
            address_column = normalized.index("address")
            label_column = normalized.index("label")
            rows = reader
        else:
            # No header: the first row is data and must not be discarded.
            address_column = BITCOIN_HEIST_ADDRESS_COLUMN
            label_column = BITCOIN_HEIST_LABEL_COLUMN
            rows = _chain([first_row], reader)

        labels = {}
        conflicts = 0
        for row in rows:
            if len(row) <= max(address_column, label_column):
                continue
            address = row[address_column].strip()
            label = row[label_column].strip()
            if not address or not label:
                continue
            if label == WHITE_LABEL and not include_white:
                continue
            previous = labels.get(address)
            if previous is None or previous == WHITE_LABEL:
                labels[address] = label
            elif label != WHITE_LABEL and label != previous:
                conflicts += 1

    if conflicts:
        logger.warning("%s rows had a conflicting anomaly label; kept the first one", conflicts)
    return labels


def _chain(*iterables):
    for iterable in iterables:
        yield from iterable


class Indexer:
    def __init__(
        self,
        logger: logging.Logger,
        sleep_time=4,
        max_transactions=1000,
        page_sleep=None,
    ):
        self.sleep_time = sleep_time
        self.logger = logger
        self.max_transactions = max_transactions
        self.page_sleep = sleep_time if page_sleep is None else page_sleep

    def index_white(
        self,
        save_path,
        block_numbers: list[int],
        tx_per_block: int = 50,
        excluded_addresses=None,
        seed: int = 42,
    ):
        """Index addresses sampled at random from each block as ``white``.

        ``excluded_addresses`` (normally every labeled anomaly address) are
        never sampled, so a known ransomware address cannot enter the
        dataset as a negative example.
        """
        graph_helper = GraphHelper(self.logger)
        os.makedirs(save_path, exist_ok=True)
        excluded_addresses = set(excluded_addresses or ())
        i = 0

        for block in block_numbers:
            candidates = [
                address
                for address in graph_helper.get_white_addresses(block)
                if address not in excluded_addresses
            ]
            # Seeded per block: reproducible, and independent of whether
            # earlier blocks were skipped or the run was resumed.
            rng = random.Random(f"{seed}:{block}")
            addresses = rng.sample(candidates, min(tx_per_block, len(candidates)))
            for address in addresses:
                self.__process_address_info(save_path, address, graph_helper, WHITE_LABEL)

                self.logger.info("i: %s", i)
                i += 1
                t.sleep(self.sleep_time)

    def index_black_addresses(self, save_path: Path, csv_path: Path, include_white=False):
        """Index labeled addresses from the CSV.

        By default only anomaly (non-``white``) addresses are indexed. The
        BitcoinHeist CSV also contains ~2.6M ``white`` addresses, which at
        one address per ``sleep_time`` seconds would take months.
        """
        labeled_addresses = read_labeled_addresses(
            csv_path, include_white=include_white, logger=self.logger
        )
        graph_helper = GraphHelper(self.logger)
        os.makedirs(save_path, exist_ok=True)
        self.logger.info("Loaded %s unique labeled addresses", len(labeled_addresses))

        i = 0

        for address, label in labeled_addresses.items():
            fetched = self.__process_address_info(save_path, address, graph_helper, str(label))

            self.logger.debug("i: %s", i)
            i += 1
            if fetched:
                t.sleep(self.sleep_time)

    def __process_address_info(
        self, save_path: Path, address: str, graph_helper: GraphHelper, label: str
    ):
        """Index one address. Returns True when the remote API was called."""
        address_file = f"{save_path}/{address}.gexf"

        if os.path.exists(address_file):
            graph, existing_label = graph_helper.load_transaction_graph_from_gexf(address_file)
            if label == WHITE_LABEL and existing_label != WHITE_LABEL:
                self.logger.info(
                    "Keeping existing anomaly label %s for %s", existing_label, address
                )
            elif existing_label != label:
                self.logger.info(
                    "Updating label for %s from %s to %s", address, existing_label, label
                )
                graph_helper.save_transaction_graph_to_gexf(graph, address_file, label)
            else:
                self.logger.debug("File for address %s already exists. Skipping...", address)
            return False

        self.logger.debug("address: %s", address)
        transactions = graph_helper.get_transactions(
            address,
            max_transactions=self.max_transactions,
            page_sleep=self.page_sleep,
        )

        if transactions:
            self.logger.debug("Transactions for address: %s", address)
            graph = graph_helper.build_transaction_graph(transactions)
            graph_helper.save_transaction_graph_to_gexf(graph, address_file, label)
        else:
            self.logger.error("No transactions indexed for %s.", address)
        return True

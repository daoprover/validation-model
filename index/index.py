import csv
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    """Fetch address histories and store them as labeled GEXF graphs.

    ``source`` provides ``get_transactions`` and ``get_white_addresses``. It
    defaults to the public blockchain.info API (``GraphHelper``), which needs
    ``sleep_time`` between requests and one worker. A local node source
    (``index.local_source.LocalNodeSource``) runs with ``sleep_time=0`` and
    several ``workers`` in parallel.
    """

    # Abort instead of silently "finishing" when the backend is down.
    MAX_CONSECUTIVE_FAILURES = 200

    def __init__(
        self,
        logger: logging.Logger,
        sleep_time=4,
        max_transactions=1000,
        page_sleep=None,
        source=None,
        workers=1,
    ):
        self.sleep_time = sleep_time
        self.logger = logger
        self.max_transactions = max_transactions
        self.page_sleep = sleep_time if page_sleep is None else page_sleep
        self.source = source
        self.workers = max(1, int(workers))
        self._lock = threading.Lock()
        self._claimed = set()
        self._consecutive_failures = 0
        self._stats = {"fetched": 0, "saved": 0, "skipped": 0, "failed": 0}
        self._started = None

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
        source = self.source or graph_helper
        os.makedirs(save_path, exist_ok=True)
        excluded_addresses = set(excluded_addresses or ())

        def index_block(block):
            candidates = [
                address
                for address in source.get_white_addresses(block)
                if address not in excluded_addresses
            ]
            # Seeded per block: reproducible, and independent of whether
            # earlier blocks were skipped or the run was resumed.
            rng = random.Random(f"{seed}:{block}")
            for address in rng.sample(candidates, min(tx_per_block, len(candidates))):
                self._index_address(save_path, address, graph_helper, source, WHITE_LABEL)

        self._run(block_numbers, index_block, unit="blocks")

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
        source = self.source or graph_helper
        os.makedirs(save_path, exist_ok=True)
        self.logger.info("Loaded %s unique labeled addresses", len(labeled_addresses))

        def index_labeled(item):
            address, label = item
            self._index_address(save_path, address, graph_helper, source, str(label))

        self._run(list(labeled_addresses.items()), index_labeled, unit="addresses")

    def _run(self, tasks, worker, unit):
        self._started = time.monotonic()
        total = len(tasks)
        if self.workers == 1:
            for done, task in enumerate(tasks, start=1):
                worker(task)
                self._report(done, total, unit)
            return
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = [pool.submit(worker, task) for task in tasks]
            try:
                for done, future in enumerate(as_completed(futures), start=1):
                    future.result()
                    self._report(done, total, unit)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise

    def _report(self, done, total, unit):
        if done % 100 and done != total:
            return
        elapsed = max(time.monotonic() - self._started, 1e-9)
        self.logger.info(
            "%s/%s %s (%.1f/s) | graphs saved %s, existing %s, failed or skipped %s",
            done, total, unit, done / elapsed,
            self._stats["saved"], self._stats["skipped"], self._stats["failed"],
        )

    def _index_address(self, save_path, address, graph_helper, source, label):
        with self._lock:
            if address in self._claimed:
                return
            self._claimed.add(address)
        fetched = self.__process_address_info(save_path, address, graph_helper, label, source)
        if fetched and self.sleep_time:
            time.sleep(self.sleep_time)

    def __process_address_info(
        self, save_path: Path, address: str, graph_helper: GraphHelper, label: str, source=None
    ):
        """Index one address. Returns True when the remote API was called."""
        source = source or graph_helper
        address_file = f"{save_path}/{address}.gexf"

        if os.path.exists(address_file):
            graph, existing_label = graph_helper.load_transaction_graph_from_gexf(address_file)
            if label == WHITE_LABEL and existing_label != WHITE_LABEL:
                self.logger.debug(
                    "Keeping existing anomaly label %s for %s", existing_label, address
                )
            elif existing_label != label:
                self.logger.info(
                    "Updating label for %s from %s to %s", address, existing_label, label
                )
                graph_helper.save_transaction_graph_to_gexf(graph, address_file, label)
            else:
                self.logger.debug("File for address %s already exists. Skipping...", address)
            self._count("skipped")
            return False

        self.logger.debug("address: %s", address)
        transactions = source.get_transactions(
            address,
            max_transactions=self.max_transactions,
            page_sleep=self.page_sleep,
        )

        if transactions:
            graph = graph_helper.build_transaction_graph(transactions)
            graph_helper.save_transaction_graph_to_gexf(graph, address_file, label)
            self._count("saved")
        else:
            self.logger.debug("No transactions indexed for %s.", address)
            self._count("failed")
        return True

    def _count(self, outcome):
        with self._lock:
            self._stats[outcome] += 1
            if outcome == "failed":
                self._consecutive_failures += 1
                failures = self._consecutive_failures
            else:
                self._consecutive_failures = 0
                failures = 0
        if failures >= self.MAX_CONSECUTIVE_FAILURES:
            raise RuntimeError(
                f"{failures} addresses in a row returned no transactions; "
                "is the data source (electrs/bitcoind or the API) reachable?"
            )

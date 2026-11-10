import typer
import sys
import os
from enum import IntEnum
import logging

from rich.logging import RichHandler
import absl.logging

from typing_extensions import Annotated

from index.index import Indexer, read_labeled_addresses
from models.gnn.gat.hyperparams import GatHyperParams
from models.gnn.gat.test_gat import TestGAT
from models.gnn.gat.train_gat import GatTrainer
from models.gnn.manual.train import ManualGNNTrainer
from utils.graph import GraphHelper

sys.path.insert(1, os.path.join(sys.path[0], "../.."))


app = typer.Typer(help="CLI for indexing Bitcoin graphs and training GNN classifiers")


SOURCE_HELP = "Where to fetch transactions: 'local' (bitcoind + electrs) or 'blockchain_info'. Defaults to dataset.source"
WORKERS_HELP = "Parallel workers for the local source. Defaults to dataset.node.workers"


def _build_indexer(hyperparams, logger, source=None, workers=None) -> Indexer:
    """Create an Indexer for the configured data source."""
    source = source or hyperparams.dataset.source
    max_transactions = hyperparams.dataset.max_transactions_per_address
    if source == "blockchain_info":
        return Indexer(logger, max_transactions=max_transactions)
    if source != "local":
        raise ValueError(f"Unknown data source {source!r}; use 'local' or 'blockchain_info'")

    from index.local_source import LocalNodeSource

    node = hyperparams.dataset.node
    local_source = LocalNodeSource(
        bitcoind_url=node.bitcoind_url,
        electrs_address=node.electrs_address,
        bitcoin_conf=node.bitcoin_conf,
        datadir=node.datadir,
        rpc_batch_size=node.rpc_batch_size,
        timeout=node.timeout,
        logger=logger,
    )
    logger.info("Local node: %s", local_source.check())
    # No public rate limit applies, so do not sleep between addresses.
    return Indexer(
        logger,
        sleep_time=0,
        page_sleep=0,
        max_transactions=max_transactions,
        source=local_source,
        workers=workers or node.workers,
    )


class VerboseMode(IntEnum):
    """
    Enum for logging verbosity
    """

    WARNING = 0
    INFO = 1
    DEBUG = 2

    def log_level(self) -> str:
        """
        Returns the string representation of the enum
        """
        return {0: "WARNING", 1: "INFO", 2: "DEBUG"}.get(self.value, "INFO")

@app.command()
def train_manual(
        verbose: Annotated[
            int,
            typer.Option(
                help="Whether to print the logs. 0 to set WARNING level only, 1 for INFO, 2 for showing triplet_network summary and debug"
            ),
        ] = 1,
) -> None:
    """
    Train the model
    ### Args:
        See the help for each argument
    """

    print("train_manual")

    logger = _get_logger(level=VerboseMode(verbose).log_level())

    try:
        trainer = ManualGNNTrainer(  logger)
        trainer.train()

    except Exception as e:
        logger.exception("Error while training the model. Aborting...")
        raise typer.Exit(code=1) from e

    logger.info("Done! Exiting...")


@app.command()
def index_white_addresses(
        verbose: Annotated[
            int,
            typer.Option(
                help="Whether to print the logs. 0 to set WARNING level only, 1 for INFO, 2 for showing triplet_network summary and debug"
            ),
        ] = 1,
        source: Annotated[str | None, typer.Option(help=SOURCE_HELP)] = None,
        workers: Annotated[int | None, typer.Option(help=WORKERS_HELP)] = None,
) -> None:
    """
    Insert new transactions in dataset
    ### Args:
        See the help for each argument
    """

    logger = _get_logger(level=VerboseMode(verbose).log_level())

    try:
        hyperparams = GatHyperParams()
    except Exception as e:
        logger.exception("Failed to initialize the ModelTester instance. Aborting...")
        raise typer.Exit(code=1) from e

    try:
        indexer = _build_indexer(hyperparams, logger, source, workers)
        excluded_addresses = set()
        if os.path.isfile(hyperparams.dataset.raw_dataset_csv):
            excluded_addresses = set(read_labeled_addresses(
                hyperparams.dataset.raw_dataset_csv, include_white=False, logger=logger
            ))
            logger.info("Excluding %s labeled anomaly addresses", len(excluded_addresses))
        else:
            logger.warning(
                "Labeled CSV %s not found; known anomaly addresses cannot be excluded",
                hyperparams.dataset.raw_dataset_csv,
            )
        indexer.index_white(
            hyperparams.dataset.raw_dataset,
            list(range(hyperparams.dataset.start_block, hyperparams.dataset.end_block, hyperparams.dataset.step)),
            hyperparams.dataset.txs_per_block,
            excluded_addresses=excluded_addresses,
            seed=hyperparams.dataset.seed,
        )

    except Exception as e:
        logger.exception("Error while indexing new transactions. Aborting...")
        raise typer.Exit(code=1) from e

    logger.info("Done! Exiting...")


@app.command()
def index_marked_addresses(
        verbose: Annotated[
            int,
            typer.Option(
                help="Whether to print the logs. 0 to set WARNING level only, 1 for INFO, 2 for showing triplet_network summary and debug"
            ),
        ] = 1,
        include_white: Annotated[
            bool,
            typer.Option(
                help="Also index rows labeled 'white' in the CSV (about 2.6M addresses for BitcoinHeist)"
            ),
        ] = False,
        source: Annotated[str | None, typer.Option(help=SOURCE_HELP)] = None,
        workers: Annotated[int | None, typer.Option(help=WORKERS_HELP)] = None,
) -> None:
    """
    Insert new transactions in dataset
    ### Args:
        See the help for each argument
    """

    logger = _get_logger(level=VerboseMode(verbose).log_level())

    try:
        hyperparams = GatHyperParams()
    except Exception as e:
        logger.exception("Failed to initialize the ModelTester instance. Aborting...")
        raise typer.Exit(code=1) from e

    try:
        indexer = _build_indexer(hyperparams, logger, source, workers)
        indexer.index_black_addresses(
            hyperparams.dataset.raw_dataset,
            hyperparams.dataset.raw_dataset_csv,
            include_white=include_white,
        )

    except Exception as e:
        logger.exception("Error while indexing new transactions. Aborting...")
        raise typer.Exit(code=1) from e

    logger.info("Done! Exiting...")

@app.command()
def build_dataset(
        verbose: Annotated[
            int,
            typer.Option(help="0 for WARNING, 1 for INFO, 2 for DEBUG"),
        ] = 1,
        workers: Annotated[int | None, typer.Option(help="Parallel processes. Defaults to dataset.scan.workers")] = None,
        end_block: Annotated[int | None, typer.Option(help="Last block to scan. Defaults to dataset.scan.end_block, else the tip")] = None,
) -> None:
    """
    Build all graphs (anomaly + white) in one parallel pass over the chain via bitcoind REST.
    Resumable: rerun the same command after an interruption.
    """
    logger = _get_logger(level=VerboseMode(verbose).log_level())
    try:
        from index.block_scan import build_dataset as run_build

        run_build(GatHyperParams(), logger, workers=workers, end_block=end_block)
    except Exception as e:
        logger.exception("Error while building the dataset. Aborting...")
        raise typer.Exit(code=1) from e
    logger.info("Done! Exiting...")


@app.command()
def test_gat(
        verbose: Annotated[
            int,
            typer.Option(
                help="Whether to print the logs. 0 to set WARNING level only, 1 for INFO, 2 for showing triplet_network summary and debug"
            ),
        ] = 1,
) -> None:
    """
    Test the model
    ### Args:
        See the help for each argument
    """

    logger = _get_logger(level=VerboseMode(verbose).log_level())

    try:
        hyperparams = GatHyperParams()
    except Exception as e:
        logger.exception("Failed to initialize the ModelTester instance. Aborting...")
        raise typer.Exit(code=1) from e

    try:
        indexer = TestGAT(hyperparams,  logger)
        indexer.test()

    except Exception as e:
        logger.exception("Error while testing the model. Aborting...")
        raise typer.Exit(code=1) from e

    logger.info("Done! Exiting...")

@app.command()
def train_gat(
        verbose: Annotated[
            int,
            typer.Option(
                help="Whether to print the logs. 0 to set WARNING level only, 1 for INFO, 2 for showing triplet_network summary and debug"
            ),
        ] = 1,
) -> None:
    """
    Train the model
    ### Args:
        See the help for each argument
    """

    logger = _get_logger(level=VerboseMode(verbose).log_level())

    try:
        hyperparams = GatHyperParams()
    except Exception as e:
        logger.exception("Failed to initialize the ModelTester instance. Aborting...")
        raise typer.Exit(code=1) from e

    try:
        indexer = GatTrainer(hyperparams,  logger)
        indexer.train_gat()

    except Exception as e:
        logger.exception("Error while training the model. Aborting...")
        raise typer.Exit(code=1) from e

    logger.info("Done! Exiting...")


@app.command()
def rebuild_graph(verbose: Annotated[
    int,
    typer.Option(
        help="Whether to print the logs. 0 to set WARNING level only, 1 for INFO, 2 for showing triplet_network summary and debug"
    ),
] = 1,):

    logger = _get_logger(level=VerboseMode(verbose).log_level())

    try:
        hyperparams = GatHyperParams()
        gh = GraphHelper(logger)
    except Exception as e:
        logger.exception("Failed to initialize the ModelTester instance. Aborting...")
        raise typer.Exit(code=1) from e

    for file_path in [f for f in os.listdir(hyperparams.dataset.train) if f.endswith('.gexf')]:
        filepath = os.path.join(hyperparams.dataset.train, file_path)
        new_path = os.path.join(hyperparams.dataset.raw_dataset, file_path)
        gh.rebuild_transaction_graph(filepath,  new_path)




@app.command()
def check(verbose: Annotated[
    int,
    typer.Option(
        help="Whether to print the logs. 0 to set WARNING level only, 1 for INFO, 2 for showing triplet_network summary and debug"
    ),
] = 1,):

    logger = _get_logger(level=VerboseMode(verbose).log_level())

    try:
        hyperparams = GatHyperParams()
        gh = GraphHelper(logger)

    except Exception as e:
        logger.exception("Failed to initialize the ModelTester instance. Aborting...")
        raise typer.Exit(code=1) from e

    for file_path in [f for f in os.listdir(hyperparams.dataset.train) if f.endswith('.gexf')]:
        g,  label = gh.load_transaction_graph_from_gexf( os.path.join(hyperparams.dataset.train, file_path))
        logger.info(f"LABEL: {label}",  )

def _get_logger(level="INFO") -> logging.Logger:
    """
    Configures the logging, and returns the logger instance

    ### Args:
    - level (str, optional): Logging level. Defaults to 'INFO'.

    ### Returns:
        logging.Logger: Instance of the logger
    """

    logging.basicConfig(
        level=level, format="%(message)s", datefmt="[%X]", handlers=[RichHandler()]
    )
    absl.logging.set_verbosity(absl.logging.ERROR)  # Disabling the TensorFlow warnings

    return logging.getLogger("rich")


if __name__ == "__main__":
    app()

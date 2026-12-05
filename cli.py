import typer
import json
import sys
import time
import os
from pathlib import Path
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
def topup_dataset(
        verbose: Annotated[
            int,
            typer.Option(help="0 for WARNING, 1 for INFO, 2 for DEBUG"),
        ] = 1,
        workers: Annotated[int | None, typer.Option(help="Parallel processes. Defaults to dataset.scan.workers")] = None,
        end_block: Annotated[int | None, typer.Option(help="Last block to scan. Use the end block of the original build")] = None,
        hyperparams_path: Annotated[
            Path, typer.Option("--hyperparams", help="Hyperparameters file with the dataset section to top up")
        ] = Path("./models/gnn/gat/hyperparams.json"),
) -> None:
    """
    Add graphs for dataset.extra_labels and dataset.extra_white_samples to an existing build.
    Only addresses without a graph are scanned; existing graphs are never touched. Resumable.
    """
    logger = _get_logger(level=VerboseMode(verbose).log_level())
    try:
        from index.block_scan import topup_dataset as run_topup

        run_topup(GatHyperParams(hyperparams_path), logger, workers=workers, end_block=end_block)
    except Exception as e:
        logger.exception("Error while topping up the dataset. Aborting...")
        raise typer.Exit(code=1) from e
    logger.info("Done! Exiting...")


@app.command()
def provider_whites(
        verbose: Annotated[
            int,
            typer.Option(help="0 for WARNING, 1 for INFO, 2 for DEBUG"),
        ] = 1,
        workers_per_provider: Annotated[int, typer.Option(help="Concurrent requests per provider")] = 2,
) -> None:
    """
    Sample dataset.provider_whites.samples from the local node and build their graphs
    from public Esplora providers, so it can run beside a local scan. Resumable.
    """
    logger = _get_logger(level=VerboseMode(verbose).log_level())
    try:
        from index.provider_whites import provider_whites as run_provider_whites

        run_provider_whites(GatHyperParams(), logger, workers_per_provider=workers_per_provider)
    except Exception as e:
        logger.exception("Error while building provider whites. Aborting...")
        raise typer.Exit(code=1) from e
    logger.info("Done! Exiting...")


@app.command()
def test_gat(
        hyperparams_path: Annotated[
            Path, typer.Option("--hyperparams", help="Hyperparameters file; one per model, e.g. models/gnn/sage/hyperparams.json")
        ] = Path("./models/gnn/gat/hyperparams.json"),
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
        hyperparams = GatHyperParams(hyperparams_path)
    except Exception as e:
        logger.exception("Failed to initialize the ModelTester instance. Aborting...")
        raise typer.Exit(code=1) from e

    try:
        indexer = TestGAT(hyperparams,  logger)
        results = indexer.test()
        logger.info("Test results: %s", {key: value for key, value in results.items() if key not in ("confusion_matrix", "families")})
        logger.info("Confusion matrix (rows true, columns predicted; %s): %s",
                    list(indexer.label_encoder.classes_), results["confusion_matrix"])
        # Appended next to the weights, so earlier evaluations are kept.
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "model_path": hyperparams.testing.model_path,
                  "test": hyperparams.dataset.test, "classes": list(indexer.label_encoder.classes_),
                  **{key: float(value) if isinstance(value, (int, float)) else value for key, value in results.items()}}
        with open(os.path.join(os.path.dirname(hyperparams.testing.model_path), "test.jsonl"), "a") as handle:
            handle.write(json.dumps(record) + "\n")

    except Exception as e:
        logger.exception("Error while testing the model. Aborting...")
        raise typer.Exit(code=1) from e

    logger.info("Done! Exiting...")


@app.command()
def tune_threshold(
        hyperparams_path: Annotated[
            Path, typer.Option("--hyperparams", help="Hyperparameters file; one per model, e.g. models/gnn/sage/hyperparams.json")
        ] = Path("./models/gnn/gat/hyperparams.json"),
        verbose: Annotated[int, typer.Option(help="0 WARNING, 1 INFO, 2 DEBUG")] = 1,
) -> None:
    """
    Choose the anomaly decision threshold for testing.model_path on the validation set
    (max anomaly F1) and append it to threshold.jsonl next to the weights.
    """
    from models.gnn.gat.threshold import tune_threshold as run_tune_threshold

    logger = _get_logger(level=VerboseMode(verbose).log_level())
    try:
        record = run_tune_threshold(GatHyperParams(hyperparams_path), logger)
    except Exception as e:
        logger.exception("Error while tuning the threshold. Aborting...")
        raise typer.Exit(code=1) from e
    logger.info("Anomaly threshold %.4f saved for %s", record["chosen"]["threshold"], record["model_path"])
    logger.info("Done! Exiting...")


@app.command()
def collect_external_labels(
        conti_dir: Annotated[Path, typer.Option(help="Folder with the conti-payments CSV files")] = Path(
            "./data/external/conti"),
        ofac_csv: Annotated[Path, typer.Option(help="OFAC SDN list (SDN.CSV)")] = Path(
            "./data/external/ofac/sdn_2026-11-13.csv"),
        output: Annotated[Path, typer.Option(help="JSON output: every address with its transactions")] = Path(
            "./data/external/extra_ransomware_addresses.json"),
        requests_per_second: Annotated[float, typer.Option(help="Per provider")] = 0.5,
        verbose: Annotated[int, typer.Option(help="0 WARNING, 1 INFO, 2 DEBUG")] = 1,
) -> None:
    """
    Conti and OFAC ransomware addresses with their transactions (Esplora providers, cut at the dataset end block).
    """
    from index.external_labels import collect_external_labels as run_collect
    from utils.label_sources import read_extra_labels

    logger = _get_logger(level=VerboseMode(verbose).log_level())
    try:
        hyperparams = GatHyperParams()
        known = dict(read_extra_labels(hyperparams.dataset.extra_labels, logger))
        known.update(read_labeled_addresses(hyperparams.dataset.raw_dataset_csv, include_white=False, logger=logger))
        config = hyperparams.dataset.provider_whites
        summary = run_collect(conti_dir, ofac_csv, output, config["providers"], config["end_block"],
                              hyperparams.dataset.max_transactions_per_address, logger,
                              requests_per_second=requests_per_second, known_labels=known)
    except Exception as e:
        logger.exception("Error while collecting external labels. Aborting...")
        raise typer.Exit(code=1) from e
    for key, count in summary.items():
        logger.info("%s: %s", key, count)
    logger.info("Done! Exiting...")


@app.command()
def build_label_table(
        output: Annotated[Path, typer.Option(help="Label table JSON")] = Path("./data/external/extra_labels_v2.json"),
        verbose: Annotated[int, typer.Option(help="0 WARNING, 1 INFO, 2 DEBUG")] = 1,
) -> None:
    """
    New anomaly labels from Conti, OFAC, GraphSense and Real-CATS (data/external), deduplicated.
    """
    import glob
    import json as json_module

    from index.external_labels import build_label_table as run_build
    from utils.label_sources import read_extra_labels

    logger = _get_logger(level=VerboseMode(verbose).log_level())
    hyperparams = GatHyperParams()
    known = dict(read_extra_labels(hyperparams.dataset.extra_labels, logger))
    known.update(read_labeled_addresses(hyperparams.dataset.raw_dataset_csv, include_white=False, logger=logger))
    whites = set(json_module.loads(Path(hyperparams.dataset.scan.checkpoint_dir, "white_addresses.json").read_text())["addresses"])
    for path in glob.glob(str(Path(hyperparams.dataset.scan.topup_checkpoint_dir) / "*white_*.json")):
        whites |= set(json_module.loads(Path(path).read_text())["addresses"])
    run_build({"conti_dir": "./data/external/conti", "ofac_csv": "./data/external/ofac/sdn_2026-11-13.csv",
               "ofac_comments": "./data/external/ofac/sdn_comments_2026-11-13.csv",
               "graphsense_dir": "./data/external/graphsense", "realcats_tsv": "./data/external/realcats/CB.tsv"},
              known, whites, output, logger, hyperparams.dataset.max_transactions_per_address)
    logger.info("Done! Exiting...")


@app.command()
def build_label_tables_v3(
        hyperparams_path: Annotated[Path, typer.Option("--hyperparams", help="Config of the current dataset")] = Path(
            "./models/gnn/sage/hyperparams_v2.json"),
        anomaly_output: Annotated[Path, typer.Option(help="New anomaly label table")] = Path(
            "./data/external/extra_labels_v3.json"),
        white_output: Annotated[Path, typer.Option(help="New labelled-white table")] = Path(
            "./data/external/hard_whites_v3.json"),
        lightning_cap: Annotated[int, typer.Option(help="Lightning channel addresses kept (random sample)")] = 15000,
        entity_cap: Annotated[int, typer.Option(help="Whites kept per service entity (random sample)")] = 3000,
        verbose: Annotated[int, typer.Option(help="0 WARNING, 1 INFO, 2 DEBUG")] = 1,
) -> None:
    """
    Hard anomalies (WatchYourBack, GraphSense) and hard whites (exchange/miner/service wallets,
    Real-CATS exchange customers, Lightning channels), deduplicated against the current dataset.
    """
    import glob
    import json as json_module
    import os

    from index.external_labels import build_label_tables_v3 as run_build
    from utils.label_sources import read_extra_labels

    logger = _get_logger(level=VerboseMode(verbose).log_level())
    dataset = GatHyperParams(hyperparams_path).dataset
    known = dict(read_extra_labels(dataset.extra_labels, logger))
    known.update(read_labeled_addresses(dataset.raw_dataset_csv, include_white=False, logger=logger))
    whites = set(json_module.loads(Path(dataset.scan.checkpoint_dir, "white_addresses.json").read_text())["addresses"])
    for path in glob.glob(str(Path(dataset.scan.checkpoint_dir).parent / "scan_topup*" / "*white_*.json")):
        whites |= set(json_module.loads(Path(path).read_text())["addresses"])
    for directory in [dataset.raw_dataset, *dataset.scan.extra_output_dirs]:
        # Every address that already has a graph (white or anomaly) stays as it is.
        whites |= {name[:-5] for name in os.listdir(directory) if name.endswith(".gexf")} - set(known)
    run_build({"watchyourback_dir": "./data/external/watchyourback_2026-11-15",
               "graphsense_dir": "./data/external/graphsense_2026-11-15",
               "realcats_benign_tsv": "./data/external/realcats_benign/BB.tsv"},
              known, whites, anomaly_output, white_output, logger, dataset.max_transactions_per_address,
              white_caps={"lightning": lightning_cap}, entity_cap=entity_cap)
    logger.info("Done! Exiting...")


@app.command()
def export_label_transactions(
        hyperparams_path: Annotated[Path, typer.Option("--hyperparams", help="Config with the graph directories")] = Path(
            "./models/gnn/sage/hyperparams_v2.json"),
        table: Annotated[Path, typer.Option(help="Label table JSON")] = Path("./data/external/extra_labels_v2.json"),
        output: Annotated[Path, typer.Option(help="Output JSON")] = Path("./data/external/extra_labels_v2_transactions.json"),
        verbose: Annotated[int, typer.Option(help="0 WARNING, 1 INFO, 2 DEBUG")] = 1,
) -> None:
    """
    Every new labeled address with its transactions, read from the built graphs.
    """
    from index.external_labels import export_label_transactions as run_export

    logger = _get_logger(level=VerboseMode(verbose).log_level())
    dataset = GatHyperParams(hyperparams_path).dataset
    run_export(table, [dataset.raw_dataset, *dataset.scan.extra_output_dirs], output, logger)
    logger.info("Done! Exiting...")


@app.command()
def pilot(
        stages: Annotated[list[str], typer.Argument(help="select, targets, count, collect, build (in that order)")],
        config: Annotated[Path, typer.Option(help="Pilot settings")] = Path("./models/pilot/pilot.json"),
        verbose: Annotated[int, typer.Option(help="0 WARNING, 1 INFO, 2 DEBUG")] = 1,
) -> None:
    """
    Deeper-graph pilot: hop1 / hop1.5 (counterparty context) / hop2 versions of the same graphs.
    """
    from index.pilot import run

    logger = _get_logger(level=VerboseMode(verbose).log_level())
    try:
        results = run(config, stages, logger)
    except Exception as e:
        logger.exception("Pilot stage failed. Aborting...")
        raise typer.Exit(code=1) from e
    if "build" in results:
        logger.info("Build: %s", results["build"])
    logger.info("Done! Exiting...")


@app.command()
def train_tabular(
        hyperparams_path: Annotated[
            Path, typer.Option("--hyperparams", help="Hyperparameters file (splits, cache, family settings, output)")
        ] = Path("./models/tabular/hyperparams.json"),
        include_time: Annotated[bool, typer.Option(help="Also use absolute time (year) features, which GNNs never see")] = False,
        verbose: Annotated[int, typer.Option(help="0 WARNING, 1 INFO, 2 DEBUG")] = 1,
) -> None:
    """
    Gradient-boosting baseline on per-graph features: threshold on validation, per-family test report.
    """
    from models.tabular.train_tabular import train_tabular as run_train_tabular

    logger = _get_logger(level=VerboseMode(verbose).log_level())
    try:
        result, *_ = run_train_tabular(GatHyperParams(hyperparams_path), logger, include_time=include_time)
    except Exception as e:
        logger.exception("Error while training the tabular baseline. Aborting...")
        raise typer.Exit(code=1) from e
    families = result["test_families"]
    logger.info("Tabular test AP %.4f, AP without %s %.4f, macro family AP %.4f",
                families["ap"], "+".join(families["dominant"]), families["ap_without_dominant"], families["macro_ap"])
    logger.info("Done! Exiting...")


@app.command()
def family_holdout(
        hyperparams_path: Annotated[
            Path, typer.Option("--hyperparams", help="Hyperparameters file; evaluation.holdout_groups lists the groups")
        ] = Path("./models/gnn/sage/hyperparams.json"),
        kind: Annotated[str, typer.Option(help="gnn (model from the file) or tabular")] = "gnn",
        verbose: Annotated[int, typer.Option(help="0 WARNING, 1 INFO, 2 DEBUG")] = 1,
) -> None:
    """
    Train one model per held-out family group and test it on that unseen group.
    """
    from evaluation.holdout import family_holdout as run_family_holdout

    logger = _get_logger(level=VerboseMode(verbose).log_level())
    try:
        results = run_family_holdout(hyperparams_path, logger, kind=kind)
    except Exception as e:
        logger.exception("Error during the family hold-out. Aborting...")
        raise typer.Exit(code=1) from e
    for r in results:
        logger.info("held out %s: AP %s (base rate %s), recall %s; seen-family test AP %.4f", r["group"],
                    r["held_out"]["ap"], r["held_out"]["base_rate"], r["held_out"]["recall"], r["seen_test"]["ap"])
    logger.info("Done! Exiting...")


@app.command()
def build_cache(
        hyperparams_path: Annotated[
            Path, typer.Option("--hyperparams", help="Hyperparameters file; one per model, e.g. models/gnn/sage/hyperparams.json")
        ] = Path("./models/gnn/gat/hyperparams.json"),
        verbose: Annotated[
            int,
            typer.Option(help="0 to set WARNING level only, 1 for INFO, 2 for DEBUG"),
        ] = 1,
) -> None:
    """
    Build the tensor cache of the train/valid/test graphs (dataset.cache_dir), once, before training
    """
    from sklearn.preprocessing import LabelEncoder

    from models.gnn.gat.train_gat import cached_dataset, graph_cache

    logger = _get_logger(level=VerboseMode(verbose).log_level())
    try:
        hyperparams = GatHyperParams(hyperparams_path)
        cache = graph_cache(hyperparams, logger)
        encoder = LabelEncoder().fit(["anomaly", "white"])
        for split in ("train", "valid", "test"):
            directory = getattr(hyperparams.dataset, split)
            if not os.path.isdir(directory):
                logger.warning("Skipping %s: %s does not exist", split, directory)
                continue
            dataset = cached_dataset(hyperparams, directory, encoder, logger, cache)
            nodes = sum(dataset.num_nodes)
            logger.info("%s: %s graphs cached, %s nodes, labels %s", split, len(dataset), nodes,
                        {label: dataset.labels.count(label) for label in sorted(set(dataset.labels))})
    except Exception as e:
        logger.exception("Error while building the graph cache. Aborting...")
        raise typer.Exit(code=1) from e
    logger.info("Done! Exiting...")


@app.command()
def audit_split(
        hyperparams_path: Annotated[
            Path, typer.Option("--hyperparams", help="Hyperparameters file naming the splits, cache and prune map")
        ] = Path("./models/gnn/sage/hyperparams_v3.json"),
        output: Annotated[Path, typer.Option(help="Report JSON")] = Path("./data/models/audit/split_audit.json"),
        workers: Annotated[int, typer.Option(help="Processes that scan GEXF address nodes")] = 4,
        addresses: Annotated[bool, typer.Option(help="Scan address nodes (target exposure, counterparty overlap)")] = True,
        verbose: Annotated[
            int,
            typer.Option(help="0 to set WARNING level only, 1 for INFO, 2 for DEBUG"),
        ] = 1,
) -> None:
    """
    Check that validation and test are safe to use: no shared graphs or transactions, plus exposure statistics
    """
    from evaluation.audit import audit_split as run_audit, write_report
    from models.gnn.gat.train_gat import graph_cache

    logger = _get_logger(level=VerboseMode(verbose).log_level())
    try:
        hyperparams = GatHyperParams(hyperparams_path)
        cache = graph_cache(hyperparams, logger)
        directories = {name: getattr(hyperparams.dataset, name) for name in ("train", "valid", "test")}
        prune = getattr(hyperparams.dataset, "prune_transactions", None)
        report = run_audit(directories, cache.dir, prune, workers=workers, scan_addresses=addresses, logger=logger)
        write_report(report, output)
        logger.info("Split audit written to %s: %s", output, "SAFE" if report["safe"] else "UNSAFE")
        logger.info("checks: %s", json.dumps(report["checks"]))
    except Exception as e:
        logger.exception("Error while auditing the split. Aborting...")
        raise typer.Exit(code=1) from e
    if not report["safe"]:
        raise typer.Exit(code=2)


@app.command()
def ensemble(
        config_path: Annotated[Path, typer.Option("--config", help="Ensemble config JSON (evaluation/ensemble.py)")]
        = Path("./models/ensemble/ensemble_v3.json"),
        verbose: Annotated[
            int,
            typer.Option(help="0 to set WARNING level only, 1 for INFO, 2 for DEBUG"),
        ] = 1,
) -> None:
    """
    Stack trained models (GNNs, tabular): logistic regression on validation scores, tested once on test
    """
    from evaluation.ensemble import run_ensemble

    logger = _get_logger(level=VerboseMode(verbose).log_level())
    try:
        run_ensemble(json.loads(config_path.read_text()), logger)
    except Exception as e:
        logger.exception("Error while building the ensemble. Aborting...")
        raise typer.Exit(code=1) from e
    logger.info("Done! Exiting...")


@app.command()
def train_gat(
        hyperparams_path: Annotated[
            Path, typer.Option("--hyperparams", help="Hyperparameters file; one per model, e.g. models/gnn/sage/hyperparams.json")
        ] = Path("./models/gnn/gat/hyperparams.json"),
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
        hyperparams = GatHyperParams(hyperparams_path)
    except Exception as e:
        logger.exception("Failed to initialize the ModelTester instance. Aborting...")
        raise typer.Exit(code=1) from e

    try:
        indexer = GatTrainer(hyperparams,  logger)
        result = indexer.train_gat()
        logger.info("Best weights: %s (%s)", result["best_model_path"], result["best_metric"])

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

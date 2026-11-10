from __future__ import annotations
import json
from pathlib import Path


class GatHyperParams:
    """
    Class for getting all triplet_network's params
    """

    def __init__(self, path: Path = Path("./models/gnn/gat/hyperparams.json")) -> None:
        """Init class"""

        with open(path, "r") as json_file:
            hyperparams_dict = json.loads(json_file.read())

            self.meta = (
                Meta.default()
                if "meta" not in hyperparams_dict
                else Meta(hyperparams_dict["meta"])
            )
            self.dataset = (
                DatasetParams.default()
                if "dataset" not in hyperparams_dict
                else DatasetParams(hyperparams_dict["dataset"])
            )
            self.training = (
                TrainingParams.default()
                if "training" not in hyperparams_dict
                else TrainingParams(hyperparams_dict["training"])
            )
            self.testing = (
                TestingParams.default()
                if "testing" not in hyperparams_dict
                else TestingParams(hyperparams_dict["testing"])
            )


class Meta:
    """
    Class containing triplet_network's meta data.
    """

    def __init__(self, json_dictionary: dict) -> None:
        self.version = json_dictionary.get("version", "v1").replace(" ", "")
        self.save_path = json_dictionary.get("save_path", "./../../assets/models/").replace(
            " ", ""
        )

    @staticmethod
    def default() -> Meta:
        return Meta({"version": "v1"})


class DatasetParams:
    """
    Class containing parameters of the dataset.
    """

    def __init__(self, json_dictionary: dict) -> None:
        self.version = json_dictionary.get("version", "v1").replace(" ", "")
        self.test = json_dictionary.get(
            "test", "./../../assets/test/"
        ).replace(" ", "")
        self.train = json_dictionary.get(
            "train", "./../../assets/train/"
        ).replace(" ", "")
        self.valid = json_dictionary.get(
            "valid", "./../../assets/valid/"
        ).replace(" ", "")
        self.raw_dataset = json_dictionary.get("raw_dataset", "./../../assets/graphs/").replace(" ", "")
        self.dataset_fraction = json_dictionary.get("dataset_fraction", 1.0)
        self.start_block = json_dictionary.get("start_block", 0)
        self.end_block = json_dictionary.get("end_block", 0)
        self.step = json_dictionary.get("step", 0)
        self.txs_per_block = json_dictionary.get("txs_per_block", 0)
        # Addresses with a longer history (pools, exchanges) are skipped.
        self.max_transactions_per_address = json_dictionary.get(
            "max_transactions_per_address", 1000
        )
        self.seed = json_dictionary.get("seed", 42)
        self.raw_dataset_csv = json_dictionary.get("raw_dataset_csv", "./../../assets/train/BitcoinHeistData.csv").replace(" ", "")
        # "local" (bitcoind + electrs) or "blockchain_info" (public API).
        self.source = json_dictionary.get("source", "blockchain_info")
        self.node = NodeParams(json_dictionary.get("node", {}))
        self.scan = ScanParams(json_dictionary.get("scan", {}))

    @staticmethod
    def default() -> DatasetParams:
        return DatasetParams({"version": "v1"})


class NodeParams:
    """Connection settings for a local bitcoind + electrs data source."""

    def __init__(self, json_dictionary: dict) -> None:
        self.bitcoind_url = json_dictionary.get("bitcoind_url", "http://127.0.0.1:8332")
        self.electrs_address = json_dictionary.get("electrs_address", "127.0.0.1:50001")
        # Only the path is configured here; credentials stay in bitcoin.conf
        # or the BITCOIND_RPC_USER / BITCOIND_RPC_PASSWORD environment variables.
        self.bitcoin_conf = json_dictionary.get("bitcoin_conf")
        self.datadir = json_dictionary.get("datadir")
        self.workers = json_dictionary.get("workers", 8)
        self.rpc_batch_size = json_dictionary.get("rpc_batch_size", 200)
        self.timeout = json_dictionary.get("timeout", 120)


class ScanParams:
    """Settings for the block-scan dataset builder (``cli.py build-dataset``)."""

    def __init__(self, json_dictionary: dict) -> None:
        self.workers = json_dictionary.get("workers", 10)
        self.chunk_size = json_dictionary.get("chunk_size", 25)
        # Last block to scan; null scans to the current tip.
        self.end_block = json_dictionary.get("end_block")
        # White-address sample, scan checkpoint and manifest live here.
        self.checkpoint_dir = json_dictionary.get("checkpoint_dir", "./data/assets/scan")


class TrainingParams:
    """
    Class containing parameters of the training.
    """

    def __init__(self, json_dictionary: dict) -> None:
        """
        Initializes the TrainingParams instance.

        ### Args:
        - json_dictionary (dict): Dictionary corresponding to the "training" key in the hyperparameters json file
        """

        self.learning_rate = json_dictionary.get("learning_rate", 1e-4)
        self.batch_size = json_dictionary.get("batch_size", 32)
        self.epochs_number = json_dictionary.get("epochs_number", 10)
        self.validation_split = json_dictionary.get("validation_split", 0.2)
        self.verbose = json_dictionary.get("verbose", 1)
        self.clipnorm = json_dictionary.get("clipnorm", 1.0)
        self.seed = json_dictionary.get("seed", 42)
        self.class_weighted_loss = json_dictionary.get("class_weighted_loss", True)

    @staticmethod
    def default() -> TrainingParams:
        """
        Returns the default training parameters
        """
        return TrainingParams(
            {
                "learning_rate": 0.00001,
                "batch_size": 32,
                "epochs_number": 4,
                "validation_split": 0.2,
                "verbose": 1,
            }
        )


class TestingParams:
    """
    Class containing parameters of the training.
    """

    def __init__(self, json_dictionary: dict) -> None:
        """
        Initializes the TrainingParams instance.

        ### Args:
        - json_dictionary (dict): Dictionary corresponding to the "testing" key in the hyperparameters json file
        """

        self.model_path = json_dictionary.get(
            "model_path", "./../../assets/model.h5"
        ).replace(" ", "")
        self.batch_size = json_dictionary.get("batch_size", 32)
        self.verbose = json_dictionary.get("verbose", 1)
        self.show_plots = json_dictionary.get("show_plots", False)

    @staticmethod
    def default() -> TrainingParams:
        """
        Returns the default training parameters
        """
        return TestingParams(
            {
                "batch_size": 32,
                "verbose": 1,
            }
        )

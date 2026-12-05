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
            # No "model" section keeps the original two-layer GraphGATConv.
            self.model = ModelParams(hyperparams_dict["model"]) if "model" in hyperparams_dict else None
            self.evaluation = EvaluationParams(hyperparams_dict.get("evaluation", {}))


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
        # How transaction time enters the edge features: "time_of_day" (the
        # paper's 6-hour UTC label, one-hot), "relative" (log seconds since the
        # graph's first transaction) or "both".
        self.edge_time_feature = json_dictionary.get("edge_time_feature", "time_of_day")
        # "base": the 5 log-scaled node aggregates; "typed" adds is-transaction
        # and is-labeled-address flags (7 features).
        self.node_features = json_dictionary.get("node_features", "base")
        # typed_chain only: file name of the node chain table in <split root>/chain_features
        # (None = node_chain_v1.npy, statistics to the chain tip).
        self.node_chain_table = json_dictionary.get("node_chain_table")
        # thesis_address only: address pairs kept per transaction (pairs with the labeled address always kept).
        self.thesis_max_pairs = json_dictionary.get("thesis_max_pairs", 100)
        # "forward": address -> tx -> address edges only; "both" adds reverse
        # edges with a direction flag, so every node hears from all neighbours.
        self.edge_direction = json_dictionary.get("edge_direction", "forward")
        # Tensor cache of the GEXF graphs (dataset/graph_cache.py), built once.
        self.cache_dir = json_dictionary.get("cache_dir", "./data/cache")
        # A transaction node keeps at most this many address neighbours
        # (seeded sample, labeled address always kept); null keeps all.
        self.max_tx_fanout = json_dictionary.get("max_tx_fanout")
        self.cache_workers = json_dictionary.get("cache_workers", 4)
        # ``prune.pkl`` of a balanced split (dataset/split.py --strategy balanced): transactions
        # removed from training graphs that share them with validation/test graphs.
        self.prune_transactions = json_dictionary.get("prune_transactions")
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
        # More labeled-address sources for ``cli.py topup-dataset``:
        # [{"path": ..., "format": "ransomwhere", "prefix": "ransomwhere"}].
        self.extra_labels = json_dictionary.get("extra_labels", [])
        # More white samples for ``cli.py topup-dataset``: [{"name", "start_block",
        # "end_block", "step", "txs_per_block", "seed"}], sampled like the original.
        self.extra_white_samples = json_dictionary.get("extra_white_samples", [])
        # Labelled whites (label tables with label "white", e.g. data/external/hard_whites_v3.json).
        self.extra_white_labels = json_dictionary.get("extra_white_labels", [])
        # Extra white samples whose histories come from Esplora providers
        # (``cli.py provider-whites``): {"samples": [...], "providers": [...],
        # "requests_per_second": 1.0, "end_block": ...}.
        self.provider_whites = json_dictionary.get("provider_whites", {"samples": [], "providers": []})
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
        # More graph directories on other disks; small graphs are spread over
        # raw_dataset and these so the disks write in parallel. A directory is
        # skipped once its disk has no more than extra_reserve_gb free.
        self.extra_output_dirs = json_dictionary.get("extra_output_dirs", [])
        self.extra_reserve_gb = json_dictionary.get("extra_reserve_gb", 30)
        # Checkpoints, frozen target list and manifest of ``cli.py topup-dataset``.
        self.topup_checkpoint_dir = json_dictionary.get("topup_checkpoint_dir", "./data/assets/scan_topup")
        # Top-up only: anomaly addresses over max_transactions_per_address still get a
        # graph from their first max_transactions_per_address transactions.
        self.capped_anomalies = bool(json_dictionary.get("capped_anomalies", False))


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
        self.weight_decay = json_dictionary.get("weight_decay", 5e-4)
        # "adamw" (decoupled weight decay, all runs before plan v1.1) or "adam" (L2 decay, the 2024 optimiser).
        self.optimizer = json_dictionary.get("optimizer", "adamw")
        # A batch holds at most batch_size graphs and max_nodes_per_batch nodes
        # (a larger graph is trained alone); null disables the node budget.
        self.max_nodes_per_batch = json_dictionary.get("max_nodes_per_batch")
        self.num_workers = json_dictionary.get("num_workers", 0)
        # Keep every cached graph in RAM instead of reading records each epoch.
        self.preload = json_dictionary.get("preload", False)
        # Best weights are saved whenever this validation metric improves:
        # val_average_precision, val_roc_auc, val_f1, val_balanced_accuracy
        # (mode "max") or val_loss (mode "min").
        self.monitor = json_dictionary.get("monitor", "val_loss")
        self.monitor_mode = json_dictionary.get("monitor_mode", "min" if self.monitor.endswith("loss") else "max")
        # Stop after this many epochs without improvement; null never stops early.
        self.early_stopping_patience = json_dictionary.get("early_stopping_patience")
        # ReduceLROnPlateau on the monitored metric: {"factor", "patience", "min_lr"}; null disables it.
        self.lr_scheduler = json_dictionary.get("lr_scheduler")
        # Run directory: <checkpoint_dir>/<meta.version>/ holds best.pt (weights),
        # best.json, last.pt (resume state), history.jsonl and run.json.
        self.checkpoint_dir = json_dictionary.get("checkpoint_dir", ".")
        # Continue from <run dir>/last.pt; a run directory is never overwritten.
        self.resume = json_dictionary.get("resume", True)
        self.log_every = json_dictionary.get("log_every", 200)
        # Limit the influence of large anomaly families (evaluation/families.py family_weights):
        # {"power": 0..1, "cap": graphs per family or null}; null = every graph weighs the same.
        self.family_balance = json_dictionary.get("family_balance")
        # Family hold-out: anomaly groups left out of training and validation, e.g.
        # ["Cerber"] or ["source:ransomwhere"] (evaluation/families.py matches).
        self.exclude_families = json_dictionary.get("exclude_families") or []
        # Tabular baseline feature set (models/tabular/features.py): "v1", "v2" (adds wallet,
        # counterparty, timing and amount features) or "v3" (adds payer and cash-out features).
        self.feature_set = json_dictionary.get("feature_set", "v1")
        self.tabular_grid = json_dictionary.get("tabular_grid")  # null or "wide"
        # Tabular estimator (models/tabular/train_tabular.py): "hgb" (gradient boosting, all runs before plan
        # v1.1), "logreg" or "rf" (plan v1.1 C8); estimator_grid overrides the estimator's default grid.
        self.estimator = json_dictionary.get("estimator", "hgb")
        self.estimator_grid = json_dictionary.get("estimator_grid")
        self.n_jobs = json_dictionary.get("n_jobs", 3)
        # Read exported feature matrices (<features_dir>/<set>_<split>.npz, evaluation/graph_meta.py) and labels
        # from graph_meta instead of the graph cache (plan v1.1 C17); null = the graph cache.
        self.features_dir = json_dictionary.get("features_dir")
        self.graph_meta = json_dictionary.get("graph_meta")
        # Restrict training / validation graphs to the names in a file (one stem per line, or an .npz with
        # "names"); forward-in-time arms (plan v1.1 C26). Null = all graphs of the split.
        self.train_names = json_dictionary.get("train_names")
        self.valid_names = json_dictionary.get("valid_names")
        # Use only these columns of the feature set (e.g. the BitcoinHeist Tier-1 subset, plan v1.1 C9).
        self.feature_columns = json_dictionary.get("feature_columns")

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
        # Anomaly when P(anomaly) >= this; null = argmax (0.5), "auto" = the last
        # `cli.py tune-threshold` result for model_path (chosen on the validation set).
        self.anomaly_threshold = json_dictionary.get("anomaly_threshold")
        # How `cli.py tune-threshold` picks it: "f1", or "f0.5" (precision weighted twice recall).
        self.threshold_criterion = json_dictionary.get("threshold_criterion", "f1")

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


class ModelParams:
    """Classifier architecture (``build_model`` in ``models/gnn/gat/model.py``).

    ``architecture``: ``graph_gat``, ``graph_sage``, ``graph_sage_autoencoder``
    or ``gcn``. GAT width is ``hidden_channels * heads``; the others use
    ``hidden_channels``. ``edge_features_to_nodes`` (default: on for SAGE/GCN,
    off for GAT) appends each node's mean incoming edge features to its inputs.
    """

    def __init__(self, json_dictionary: dict) -> None:
        self.architecture = json_dictionary.get("architecture", "graph_gat")  # also graph_gine
        self.hidden_channels = json_dictionary.get("hidden_channels", 32)
        self.heads = json_dictionary.get("heads", 4)
        self.num_layers = json_dictionary.get("num_layers", 3)
        self.dropout = json_dictionary.get("dropout", 0.3)
        self.attention_dropout = json_dictionary.get("attention_dropout", 0.1)
        self.pooling = json_dictionary.get("pooling", ["mean", "max", "target"])
        self.edge_features_to_nodes = json_dictionary.get("edge_features_to_nodes")
        self.aggr = json_dictionary.get("aggr", "mean")  # GraphSAGE neighbour aggregation
        self.encoded_channels = json_dictionary.get("encoded_channels", 16)  # autoencoder code size
        self.reconstruction_weight = json_dictionary.get("reconstruction_weight", 0.1)
        # Add the graph's tabular features (models/tabular/features.py) to the readout:
        # false, true (feature set "v1") or a feature set name ("v2").
        self.graph_features = json_dictionary.get("graph_features", False)


class EvaluationParams:
    """Fair-evaluation settings (``evaluation`` section).

    - ``dominant_families``: reported separately (AP without them), e.g. Cerber and Locky.
    - ``min_family_count``: families with fewer test graphs are left out of macro averages.
    - ``holdout_groups``: family groups for ``cli.py family-holdout``; each is trained
      without and tested on (see ``evaluation/families.py`` for the group syntax).
    - ``holdout_version_prefix``: run directory prefix of the hold-out runs.
    """

    def __init__(self, json_dictionary: dict) -> None:
        self.dominant_families = json_dictionary.get("dominant_families", ["Cerber", "Locky"])
        self.min_family_count = json_dictionary.get("min_family_count", 10)
        self.holdout_groups = json_dictionary.get("holdout_groups", [])
        self.holdout_version_prefix = json_dictionary.get("holdout_version_prefix", "holdout")

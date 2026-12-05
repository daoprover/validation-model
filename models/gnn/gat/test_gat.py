import os
import sys
from torch_geometric.loader import DataLoader
import torch
import logging
from sklearn.preprocessing import LabelEncoder

from dataset.graph_cache import NodeBudgetBatchSampler
from dataset.group_split import transaction_overlap
from models.gnn.gat.hyperparams import GatHyperParams
from tester.tester import Tester

sys.path.insert(1, os.path.join(sys.path[0], "../../.."))

from models.gnn.gat.model import build_model


class TestGAT(Tester):
    def __init__(self, hyperparams: GatHyperParams, logger: logging.Logger, labels=None, directory=None,
                 check_leakage=True):
        from models.gnn.gat.train_gat import cached_dataset, graph_cache, input_dims

        if labels is None:
            labels = ["anomaly", "white"]
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(labels)
        self.hyperparams = hyperparams
        cache = graph_cache(hyperparams, logger)
        directory = directory or hyperparams.dataset.test
        dataset = cached_dataset(hyperparams, directory, self.label_encoder, logger, cache)
        if len(dataset) == 0:
            raise ValueError(f"No .gexf graphs found in {directory}")
        if check_leakage and os.path.isdir(hyperparams.dataset.train):
            training_dataset = cached_dataset(hyperparams, hyperparams.dataset.train, self.label_encoder, logger, cache)
            overlap = transaction_overlap(training_dataset.transaction_sets(), dataset.transaction_sets())
            if overlap:
                raise ValueError(f"Train/test transaction leakage detected ({len(overlap)} shared transactions)")
        max_nodes = getattr(hyperparams.training, "max_nodes_per_batch", None) if hasattr(hyperparams, "training") else None
        self.loader = DataLoader(
            dataset,
            batch_sampler=NodeBudgetBatchSampler(dataset.num_nodes, self.hyperparams.testing.batch_size, max_nodes,
                                                 shuffle=False),
        )

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        node_dim, edge_dim = input_dims(hyperparams)
        self.model = build_model(getattr(hyperparams, "model", None), node_dim, edge_dim, len(labels)).to(self.device)
        self.model.load_state_dict(torch.load(
            self.hyperparams.testing.model_path,
            map_location=self.device,
            weights_only=True,
        ))
        self.model.eval()
        self.logger = logger

        super().__init__(device=self.device, logger=self.logger, model=self.model)

    def test(self):
        from models.gnn.gat.threshold import resolve_threshold

        testing = self.hyperparams.testing
        evaluation = getattr(self.hyperparams, "evaluation", None)
        return super().test(
            self.loader,
            self.label_encoder,
            show_plots=testing.show_plots,
            anomaly_threshold=resolve_threshold(getattr(testing, "anomaly_threshold", None), testing.model_path),
            raw_labels=self.loader.dataset.raw_labels,  # unshuffled loader: dataset order
            dominant_families=tuple(getattr(evaluation, "dominant_families", ("Cerber", "Locky"))),
            min_family_count=getattr(evaluation, "min_family_count", 10),
        )

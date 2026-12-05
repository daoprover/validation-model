"""GraphSAGE with a node-feature autoencoder, on the shared residual body (``models/gnn/base.py``).

An autoencoder compresses each node's inputs to ``encoded_channels``; the
code feeds the GraphSAGE layers. Both parts train together: the training loss
adds ``reconstruction_weight`` × MSE between the decoder output and the
node inputs (``auxiliary_loss``).

Fixes over the first prototype: the classifier averaged over the whole batch
and returned ``sigmoid`` scores to an ``nll_loss`` that expects log
probabilities; the decoder's sigmoid could not reconstruct the (signed log)
features; inputs were 2 random features; the autoencoder was trained on its
own beforehand with learning rate 1e-5.
"""

import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

from models.gnn.base import POOLINGS, ResidualGraphClassifier


class Autoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, encoded_dim, dropout=0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, encoded_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(encoded_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        return encoded, self.decoder(encoded)


class GraphSAGEWithAutoencoder(ResidualGraphClassifier):
    def __init__(self, in_channels, edge_in_channels, num_classes=2, hidden_channels=128, num_layers=3,
                 dropout=0.3, pooling=POOLINGS, aggr="mean", encoded_channels=16, reconstruction_weight=0.1,
                 edge_features_to_nodes=True, graph_feature_channels=0):
        self.aggr = aggr
        self.encoded_channels = encoded_channels
        self.reconstruction_weight = reconstruction_weight
        super().__init__(in_channels, edge_in_channels, hidden_channels, num_classes=num_classes,
                         num_layers=num_layers, dropout=dropout, pooling=pooling,
                         edge_features_to_nodes=edge_features_to_nodes,
                         graph_feature_channels=graph_feature_channels)
        self.autoencoder = Autoencoder(self.node_input_channels, hidden_channels, encoded_channels)

    def build_input(self, in_channels, width):
        return nn.Linear(self.encoded_channels, width)

    def build_conv(self, width, edge_in_channels):
        return SAGEConv(width, width, aggr=self.aggr)

    def convolve(self, conv, x, edge_index, edge_attr):
        return conv(x, edge_index)

    def embed(self, x):
        encoded, decoded = self.autoencoder(x)
        self.auxiliary_loss = self.reconstruction_weight * F.mse_loss(decoded, x) if self.training else None
        return self.input(encoded)

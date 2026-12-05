"""GINE graph classifier on the shared residual body (``models/gnn/base.py``).

GINEConv (Hu et al., 2020) adds each edge's features to the neighbour's
message before an MLP, so amounts, fees and sizes shape the messages
directly instead of reaching the nodes as averages; its sum aggregation keeps
how many counterparties a node has, which mean aggregation (SAGE) loses.
"""

import torch.nn as nn
from torch_geometric.nn import GINEConv

from models.gnn.base import POOLINGS, ResidualGraphClassifier


class GraphGINE(ResidualGraphClassifier):
    def __init__(self, in_channels, edge_in_channels, num_classes=2, hidden_channels=128, num_layers=3,
                 dropout=0.3, pooling=POOLINGS, edge_features_to_nodes=False, graph_feature_channels=0):
        super().__init__(in_channels, edge_in_channels, hidden_channels, num_classes=num_classes,
                         num_layers=num_layers, dropout=dropout, pooling=pooling,
                         edge_features_to_nodes=edge_features_to_nodes,
                         graph_feature_channels=graph_feature_channels)

    def build_conv(self, width, edge_in_channels):
        mlp = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width), nn.ReLU(), nn.Linear(width, width))
        return GINEConv(mlp, train_eps=True, edge_dim=edge_in_channels)

    def convolve(self, conv, x, edge_index, edge_attr):
        return conv(x, edge_index, edge_attr)

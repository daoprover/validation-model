"""GCN graph classifier on the shared residual body (``models/gnn/base.py``).

Fixes over the first prototype: pooling averaged over the whole batch
(``torch.mean(x, dim=0)``), giving one prediction per batch instead of per
graph, and inputs were 2 random features. Now pooling is per graph, the real
node features are used and edge features reach the nodes as inputs
(``edge_features_to_nodes``; GCNConv has no edge-feature input).
"""

from torch_geometric.nn import GCNConv

from models.gnn.base import POOLINGS, ResidualGraphClassifier


class GCN(ResidualGraphClassifier):
    def __init__(self, in_channels, edge_in_channels, num_classes=2, hidden_channels=128, num_layers=3,
                 dropout=0.3, pooling=POOLINGS, edge_features_to_nodes=True, graph_feature_channels=0):
        super().__init__(in_channels, edge_in_channels, hidden_channels, num_classes=num_classes,
                         num_layers=num_layers, dropout=dropout, pooling=pooling,
                         edge_features_to_nodes=edge_features_to_nodes,
                         graph_feature_channels=graph_feature_channels)

    def build_conv(self, width, edge_in_channels):
        return GCNConv(width, width)

    def convolve(self, conv, x, edge_index, edge_attr):
        return conv(x, edge_index)

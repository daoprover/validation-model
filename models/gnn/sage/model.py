"""GraphSAGE graph classifier on the shared residual body (``models/gnn/base.py``).

Fixes over the first prototype: edge features were passed to ``SAGEConv`` as
its ``size`` argument (SAGEConv has no edge-feature input) and inputs were 2
random features; now edge features reach the nodes as inputs
(``edge_features_to_nodes``) and the real 7 node features are used.
"""

from torch_geometric.nn import SAGEConv

from models.gnn.base import POOLINGS, ResidualGraphClassifier


class GraphSAGE(ResidualGraphClassifier):
    def __init__(self, in_channels, edge_in_channels, num_classes=2, hidden_channels=128, num_layers=3,
                 dropout=0.3, pooling=POOLINGS, aggr="mean", edge_features_to_nodes=True, graph_feature_channels=0):
        self.aggr = aggr
        super().__init__(in_channels, edge_in_channels, hidden_channels, num_classes=num_classes,
                         num_layers=num_layers, dropout=dropout, pooling=pooling,
                         edge_features_to_nodes=edge_features_to_nodes,
                         graph_feature_channels=graph_feature_channels)

    def build_conv(self, width, edge_in_channels):
        return SAGEConv(width, width, aggr=self.aggr)

    def convolve(self, conv, x, edge_index, edge_attr):
        return conv(x, edge_index)

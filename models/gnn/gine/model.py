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


class GraphGINE2024(nn.Module):
    """The 2024 thesis network, unchanged (``git show e0f4a38:models/gnn/gat/model.py``, class ``GraphGINConv``):
    two GINEConv layers of width 16 (MLP in -> 16 -> 16, fixed epsilon), ReLU and LayerNorm between them,
    global max pooling and a 16 -> 32 -> classes head with LayerNorm and dropout 0.3. Registered as
    architecture ``graph_gine_2024`` (plan v1.1 C7). Attribute names match the 2024 state_dict."""

    def __init__(self, in_channels, edge_in_channels, num_classes=2):
        super().__init__()
        nn1 = nn.Sequential(nn.Linear(in_channels, 16), nn.ReLU(), nn.Linear(16, 16))
        self.conv1 = GINEConv(nn1, edge_dim=edge_in_channels)
        nn2 = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 16))
        self.conv2 = GINEConv(nn2, edge_dim=edge_in_channels)
        self.fc1 = nn.Linear(16, 32)
        self.fc2 = nn.Linear(32, num_classes)
        self.dropout = nn.Dropout(p=0.3)
        self.norm1 = nn.LayerNorm(16)
        self.norm2 = nn.LayerNorm(32)
        self.auxiliary_loss = None

    def forward(self, data):
        import torch.nn.functional as F
        from torch_geometric.nn import global_max_pool

        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        if batch is None:
            import torch

            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        x = self.conv1(x, edge_index, edge_attr)
        x = F.relu(x)
        x = self.norm1(x)
        x = self.conv2(x, edge_index, edge_attr)
        x = F.relu(x)
        x = global_max_pool(x, batch)
        x = self.fc1(x)
        x = self.norm2(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)

"""Shared body of the graph classifiers (GAT, GraphSAGE, GCN, GraphSAGE + autoencoder).

Every architecture has the same shape, so a comparison measures the message
passing layer and nothing else:

    input projection -> num_layers residual blocks (conv -> LayerNorm -> ELU -> dropout)
    -> readout (mean / max / labeled-address embedding) -> MLP head -> log_softmax

``graph_feature_channels`` adds the graph's tabular features
(``data.graph_features``, see ``models/tabular/features.py``) to the readout
through a small projection, so the head sees global statistics (totals,
degrees, timing) next to the learned embedding.

Layers without edge-feature support (SAGEConv, GCNConv) can get the edge
features as node inputs instead (``edge_features_to_nodes``): each node gets
the mean feature vector of its incoming edges (with ``edge_direction: both``
these are all its edges), appended to its own features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.utils import scatter

POOLINGS = ("mean", "max", "target")


def incoming_edge_mean(edge_index, edge_attr, num_nodes):
    """Mean of the incoming edge features of every node (zeros for nodes without one)."""
    if edge_attr is None or edge_attr.numel() == 0:
        width = 0 if edge_attr is None else edge_attr.size(1)
        return torch.zeros(num_nodes, width, device=edge_index.device)
    return scatter(edge_attr, edge_index[1], dim=0, dim_size=num_nodes, reduce="mean")


class ResidualGraphClassifier(nn.Module):
    """Base class; subclasses build ``self.convs`` and implement ``convolve``.

    Attribute names (``input``, ``convs``, ``norms``, ``head``) are part of the
    saved ``state_dict`` format, shared with ``GraphGAT`` checkpoints.
    """

    def __init__(self, in_channels, edge_in_channels, width, num_classes=2, num_layers=3, dropout=0.3,
                 pooling=POOLINGS, edge_features_to_nodes=False, graph_feature_channels=0):
        super().__init__()
        unknown = set(pooling) - set(POOLINGS)
        if unknown or not pooling:
            raise ValueError(f"pooling must be a non-empty subset of {POOLINGS}, got {pooling}")
        self.width = width
        self.pooling = tuple(pooling)
        self.edge_features_to_nodes = edge_features_to_nodes
        self.node_input_channels = in_channels + (edge_in_channels if edge_features_to_nodes else 0)
        self.input = self.build_input(self.node_input_channels, width)
        self.convs = nn.ModuleList(self.build_conv(width, edge_in_channels) for _ in range(num_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(num_layers))
        self.dropout = nn.Dropout(p=dropout)
        self.graph_feature_channels = graph_feature_channels
        if graph_feature_channels:
            self.graph_input = nn.Sequential(nn.Linear(graph_feature_channels, width), nn.LayerNorm(width), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(width * (len(self.pooling) + (1 if graph_feature_channels else 0)), width),
            nn.LayerNorm(width),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(width, num_classes),
        )
        # Extra training loss of the last forward pass (e.g. reconstruction); None if the model has none.
        self.auxiliary_loss = None

    def build_input(self, in_channels, width):
        return nn.Linear(in_channels, width)

    def build_conv(self, width, edge_in_channels):
        raise NotImplementedError

    def convolve(self, conv, x, edge_index, edge_attr):
        raise NotImplementedError

    def node_inputs(self, data):
        x = data.x
        if self.edge_features_to_nodes:
            x = torch.cat([x, incoming_edge_mean(data.edge_index, data.edge_attr, x.size(0)).to(x.dtype)], dim=1)
        return x

    def embed(self, x):
        return self.input(x)

    def forward(self, data):
        edge_index, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        x = self.node_inputs(data)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        x = self.embed(x)
        for conv, norm in zip(self.convs, self.norms):
            x = x + self.dropout(F.elu(norm(self.convolve(conv, x, edge_index, edge_attr))))
        pooled = []
        for kind in self.pooling:
            if kind == "mean":
                pooled.append(global_mean_pool(x, batch))
            elif kind == "max":
                pooled.append(global_max_pool(x, batch))
            else:
                mask = data.target_mask.unsqueeze(1).to(x.dtype)
                pooled.append(global_add_pool(x * mask, batch))
        if self.graph_feature_channels:
            pooled.append(self.graph_input(data.graph_features.to(x.dtype)))
        return F.log_softmax(self.head(torch.cat(pooled, dim=1)), dim=1)

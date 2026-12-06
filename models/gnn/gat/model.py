import torch
from torch_geometric.nn import GATConv, global_max_pool
import torch.nn as nn
import torch.nn.functional as F

from models.gnn.base import POOLINGS, ResidualGraphClassifier


class GraphGATConv(torch.nn.Module):
    def __init__(self, in_channels, edge_in_channels, num_classes=2, heads=4):
        super(GraphGATConv, self).__init__()

        # First GAT layer: Multi-head with 'heads' attention heads
        self.conv1 = GATConv(in_channels, 16, heads=heads, edge_dim=edge_in_channels, concat=True)

        # Second GAT layer: Multi-head with 'heads' attention heads
        self.conv2 = GATConv(16 * heads, 16, heads=heads, edge_dim=edge_in_channels, concat=True)

        # Fully connected layers after pooling
        self.fc1 = nn.Linear(16 * heads, 32)
        self.fc2 = nn.Linear(32, num_classes)

        # Dropout and LayerNorm
        self.dropout = nn.Dropout(p=0.4)
        self.norm1 = nn.LayerNorm(16 * heads)
        self.norm2 = nn.LayerNorm(32)

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch

        # First GAT convolution + ReLU + normalization
        x = self.conv1(x, edge_index, edge_attr)
        x = F.relu(x)
        x = self.norm1(x)

        # Second GAT convolution + ReLU
        x = self.conv2(x, edge_index, edge_attr)
        x = F.relu(x)

        # Global max pooling
        x = global_max_pool(x, batch)

        # Fully connected layers
        x = self.fc1(x)
        x = self.norm2(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return F.log_softmax(x, dim=1)

class GraphGAT(ResidualGraphClassifier):
    """Configurable GAT graph classifier (``hyperparams.json`` → ``model``).

    Input projection, ``num_layers`` residual GAT blocks (GATConv with edge
    features → LayerNorm → ELU → dropout) and a readout that concatenates the
    chosen poolings: ``mean`` and ``max`` over all nodes and ``target``, the
    embedding of the labeled address itself (``data.target_mask``).
    """

    POOLINGS = POOLINGS

    def __init__(self, in_channels, edge_in_channels, num_classes=2, hidden_channels=32, heads=4,
                 num_layers=3, dropout=0.3, attention_dropout=0.1, pooling=("mean", "max", "target"),
                 edge_features_to_nodes=False, graph_feature_channels=0):
        self.hidden_channels, self.heads, self.attention_dropout = hidden_channels, heads, attention_dropout
        super().__init__(in_channels, edge_in_channels, hidden_channels * heads, num_classes=num_classes,
                         num_layers=num_layers, dropout=dropout, pooling=pooling,
                         edge_features_to_nodes=edge_features_to_nodes,
                         graph_feature_channels=graph_feature_channels)

    def build_conv(self, width, edge_in_channels):
        return GATConv(width, self.hidden_channels, heads=self.heads, edge_dim=edge_in_channels, concat=True,
                       dropout=self.attention_dropout)

    def convolve(self, conv, x, edge_index, edge_attr):
        return conv(x, edge_index, edge_attr)


ARCHITECTURES = ("graph_gat_conv", "graph_gat", "graph_sage", "graph_sage_autoencoder", "gcn", "graph_gine",
                 "graph_gine_2024")


def graph_feature_channels(model_params):
    """Width of ``data.graph_features`` when ``model.graph_features`` is on, else 0."""
    feature_set = graph_feature_set(model_params)
    if not feature_set:
        return 0
    from models.tabular.features import feature_columns

    return len(feature_columns(feature_set))


def graph_feature_set(model_params):
    """``model.graph_features``: false -> None, true -> "v1", or the feature set name."""
    value = getattr(model_params, "graph_features", False) if model_params else False
    if not value:
        return None
    return "v1" if value is True else str(value)


def build_model(model_params, in_channels, edge_in_channels, num_classes=2):
    """The classifier named by ``model_params.architecture``.

    No ``model`` section (or ``graph_gat_conv``) gives the original two-layer
    ``GraphGATConv``. ``graph_gat``, ``graph_sage``, ``graph_sage_autoencoder``
    and ``gcn`` share one residual body and readout (``models/gnn/base.py``).
    """
    architecture = getattr(model_params, "architecture", "graph_gat_conv") if model_params else "graph_gat_conv"
    if architecture == "graph_gat_conv":
        return GraphGATConv(in_channels=in_channels, edge_in_channels=edge_in_channels, num_classes=num_classes)
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown model architecture {architecture!r}; known: {ARCHITECTURES}")
    if architecture == "graph_gine_2024":
        # The literal 2024 network (plan v1.1 C7): no width, depth, pooling or graph-level options.
        from models.gnn.gine.model import GraphGINE2024

        if graph_feature_set(model_params):
            raise ValueError("graph_gine_2024 takes no graph-level features")
        return GraphGINE2024(in_channels=in_channels, edge_in_channels=edge_in_channels, num_classes=num_classes)
    common = dict(
        in_channels=in_channels,
        edge_in_channels=edge_in_channels,
        num_classes=num_classes,
        num_layers=model_params.num_layers,
        dropout=model_params.dropout,
        pooling=tuple(model_params.pooling),
        graph_feature_channels=graph_feature_channels(model_params),
    )
    edge_features_to_nodes = getattr(model_params, "edge_features_to_nodes", None)
    if architecture == "graph_gat":
        return GraphGAT(hidden_channels=model_params.hidden_channels, heads=model_params.heads,
                        attention_dropout=model_params.attention_dropout,
                        edge_features_to_nodes=bool(edge_features_to_nodes), **common)
    # SAGEConv and GCNConv take no edge features: by default they get them as node inputs.
    common["edge_features_to_nodes"] = True if edge_features_to_nodes is None else bool(edge_features_to_nodes)
    if architecture == "graph_gine":
        from models.gnn.gine.model import GraphGINE

        common.pop("edge_features_to_nodes")
        return GraphGINE(hidden_channels=model_params.hidden_channels,
                         edge_features_to_nodes=bool(edge_features_to_nodes), **common)
    if architecture == "graph_sage":
        from models.gnn.sage.model import GraphSAGE

        return GraphSAGE(hidden_channels=model_params.hidden_channels, aggr=model_params.aggr, **common)
    if architecture == "graph_sage_autoencoder":
        from models.gnn.encoder.model import GraphSAGEWithAutoencoder

        return GraphSAGEWithAutoencoder(hidden_channels=model_params.hidden_channels, aggr=model_params.aggr,
                                        encoded_channels=model_params.encoded_channels,
                                        reconstruction_weight=model_params.reconstruction_weight, **common)
    from models.gnn.gcn.model import GCN

    return GCN(hidden_channels=model_params.hidden_channels, **common)

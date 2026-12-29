"""One shared architecture; only the layer type differs between models."""
import torch.nn.functional as F
from torch import nn

from .layers import GATLayer, GCNLayer, MLPLayer, SAGELayer

MODELS = ["MLP", "GCN", "GraphSAGE", "GAT"]
GAT_HEADS = 8


def make_layer(kind, in_dim, out_dim, dropout, last):
    if kind == "GAT":
        if last:
            return GATLayer(in_dim, out_dim, 1, concat=False, attn_dropout=dropout)
        # out_dim is the total width, so GAT hidden states match the other models
        return GATLayer(in_dim, out_dim // GAT_HEADS, GAT_HEADS, attn_dropout=dropout)
    return {"MLP": MLPLayer, "GCN": GCNLayer, "GraphSAGE": SAGELayer}[kind](in_dim, out_dim)


class Net(nn.Module):
    """dropout -> layer -> activation, repeated; the last layer outputs logits."""

    def __init__(self, kind, in_dim, hidden, out_dim, num_layers=2, dropout=0.5):
        super().__init__()
        dims = [in_dim] + [hidden] * (num_layers - 1) + [out_dim]
        self.layers = nn.ModuleList(
            make_layer(kind, dims[k], dims[k + 1], dropout, k == num_layers - 1)
            for k in range(num_layers))
        self.dropout = dropout
        self.act = F.elu if kind == "GAT" else F.relu

    def forward(self, x, edge_index, return_hidden=False):
        hidden = []
        for k, layer in enumerate(self.layers):
            x = layer(F.dropout(x, self.dropout, self.training), edge_index)
            if k < len(self.layers) - 1:
                x = self.act(x)
                hidden.append(x)
        return (x, hidden) if return_hidden else x

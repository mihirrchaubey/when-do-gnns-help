"""Dataset loading (via PyTorch Geometric) and homophily measures."""
import torch
from torch_geometric.datasets import HeterophilousGraphDataset, Planetoid
from torch_geometric.transforms import NormalizeFeatures

DATASETS = ["Cora", "CiteSeer", "PubMed", "Roman-empire"]


def load(name, root="data"):
    if name == "Roman-empire":
        return HeterophilousGraphDataset(root, name)[0]
    # split="public": 20 training nodes per class, 500 validation, 1000 test
    return Planetoid(root, name, split="public", transform=NormalizeFeatures())[0]


def num_splits(data):
    return data.train_mask.size(1) if data.train_mask.dim() == 2 else 1


def masks(data, split):
    ms = (data.train_mask, data.val_mask, data.test_mask)
    return tuple(m[:, split] if m.dim() == 2 else m for m in ms)


def homophily(edge_index, y):
    """Edge, node and adjusted homophily (self-loops ignored)."""
    src, dst = edge_index[:, edge_index[0] != edge_index[1]]
    n = y.numel()
    same = (y[src] == y[dst]).double()
    deg = torch.zeros(n, dtype=torch.double).index_add_(0, dst, torch.ones_like(same))
    agree = torch.zeros(n, dtype=torch.double).index_add_(0, dst, same)
    has_nb = deg > 0
    edge_h = same.mean().item()
    node_h = (agree[has_nb] / deg[has_nb]).mean().item()
    # Adjusted: subtract the agreement expected if edges ignored the labels
    # but kept node degrees, then rescale so that perfect homophily is 1.
    class_deg = torch.zeros(int(y.max()) + 1, dtype=torch.double).index_add_(0, y, deg)
    expected = ((class_deg / deg.sum()) ** 2).sum().item()
    return {"edge": edge_h, "node": node_h,
            "adjusted": (edge_h - expected) / (1 - expected)}

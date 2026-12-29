from gnn.data import load
from gnn.train import device, train_once


def test_same_seed_same_result():
    d = load("Cora").to(device())
    cfg = dict(lr=0.01, dropout=0.6, weight_decay=5e-4)
    assert train_once(d, "GAT", cfg, 0) == train_once(d, "GAT", cfg, 0)

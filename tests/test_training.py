import json

import pytest

from gnn.data import load
from gnn.train import device, train_once


def test_same_seed_same_result():
    d = load("Cora").to(device())
    cfg = dict(lr=0.01, dropout=0.6, weight_decay=5e-4)
    assert train_once(d, "GAT", cfg, 0) == train_once(d, "GAT", cfg, 0)


@pytest.mark.parametrize("name,kind", [("Cora", "GCN"), ("Cora", "GAT"),
                                       ("CiteSeer", "GCN")])
def test_reproduces_saved_result(name, kind):
    """The published runs still come out of the current code (same machine only)."""
    with open(f"results/{name}/{kind}.json") as f:
        saved = json.load(f)["final"][0]
    cfg = saved.pop("cfg")
    assert train_once(load(name).to(device()), kind, cfg, saved["seed"]) == saved

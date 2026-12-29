"""Check our layers (outputs and gradients) against PyTorch Geometric's."""
import pytest
import torch
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from torch_geometric.utils import homophily as pyg_homophily

from gnn.data import homophily, load
from gnn.layers import GATLayer, GCNLayer, MLPLayer, SAGELayer


def random_graph():
    torch.manual_seed(0)
    n = 40
    adj = torch.rand(n, n) < 0.1
    adj = (adj | adj.T).fill_diagonal_(False)
    adj[-1] = adj[:, -1] = False  # one isolated node
    return torch.randn(n, 12, dtype=torch.double), adj.nonzero().T


def cora():
    d = load("Cora")
    return d.x.double(), d.edge_index


def build(kind, f):
    """(our layer, PyG layer, {our parameter: PyG parameter}) with equal weights."""
    if kind == "GCN":
        a, b = GCNLayer(f, 8), GCNConv(f, 8)
        pairs = [(a.weight, b.lin.weight, True), (a.bias, b.bias, False)]
    elif kind == "GraphSAGE":
        a, b = SAGELayer(f, 8), SAGEConv(f, 8)
        pairs = [(a.weight_neigh, b.lin_l.weight, True), (a.bias, b.lin_l.bias, False),
                 (a.weight_self, b.lin_r.weight, True)]
    else:
        concat = kind == "GAT-concat"
        a, b = GATLayer(f, 4, 3, concat=concat), GATConv(f, 4, 3, concat=concat)
        pairs = [(a.weight, b.lin.weight, True), (a.att_src, b.att_src, False),
                 (a.att_dst, b.att_dst, False), (a.bias, b.bias, False)]
    a, b = a.double(), b.double()
    with torch.no_grad():
        for ours, theirs, transpose in pairs:
            ours.copy_(torch.randn_like(ours))
            theirs.copy_(ours.T if transpose else ours)
    return a, b, pairs


@pytest.mark.parametrize("graph", [random_graph, cora])
@pytest.mark.parametrize("kind", ["GCN", "GraphSAGE", "GAT-concat", "GAT-mean"])
def test_matches_pyg(kind, graph):
    x, ei = graph()
    ours, theirs, pairs = build(kind, x.size(1))
    out_a, out_b = ours(x, ei), theirs(x, ei)
    torch.testing.assert_close(out_a, out_b, rtol=1e-9, atol=1e-9)
    target = torch.randn_like(out_a)
    (out_a * target).sum().backward()
    (out_b * target).sum().backward()
    for p, q, transpose in pairs:
        torch.testing.assert_close(p.grad, q.grad.T if transpose else q.grad,
                                   rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("graph", [random_graph, cora])
@pytest.mark.parametrize("kind", ["GCN", "GAT-concat", "GAT-mean"])
def test_separate_self_matches_pyg(kind, graph):
    """Variant = PyG layer without self-loops + a bias-free linear map of the node."""
    x, ei = graph()
    f = x.size(1)
    concat = kind == "GAT-concat"
    if kind == "GCN":
        ours, theirs = GCNLayer(f, 8, separate_self=True), GCNConv(f, 8, add_self_loops=False)
        pairs = []
    else:
        ours = GATLayer(f, 4, 3, concat=concat, separate_self=True)
        theirs = GATConv(f, 4, 3, concat=concat, add_self_loops=False)
        pairs = [(ours.att_src, theirs.att_src, False), (ours.att_dst, theirs.att_dst, False)]
    own = torch.nn.Linear(f, ours.bias.numel(), bias=False).double()
    ours, theirs = ours.double(), theirs.double()
    pairs += [(ours.weight, theirs.lin.weight, True), (ours.bias, theirs.bias, False),
              (ours.weight_self, own.weight, True)]
    with torch.no_grad():
        for p, q, transpose in pairs:
            p.copy_(torch.randn_like(p))
            q.copy_(p.T if transpose else p)
    out_a, out_b = ours(x, ei), theirs(x, ei) + own(x)
    torch.testing.assert_close(out_a, out_b, rtol=1e-9, atol=1e-9)
    target = torch.randn_like(out_a)
    (out_a * target).sum().backward()
    (out_b * target).sum().backward()
    for p, q, transpose in pairs:
        torch.testing.assert_close(p.grad, q.grad.T if transpose else q.grad,
                                   rtol=1e-8, atol=1e-8)


def test_mlp_matches_linear():
    x, _ = random_graph()
    a, b = MLPLayer(12, 8).double(), torch.nn.Linear(12, 8).double()
    with torch.no_grad():
        b.weight.copy_(a.weight.T)
        b.bias.copy_(a.bias)
    torch.testing.assert_close(a(x), b(x))


@pytest.mark.parametrize("name", ["Cora", "Roman-empire"])
def test_homophily_matches_pyg(name):
    d = load(name)
    h = homophily(d.edge_index, d.y)
    assert h["edge"] == pytest.approx(pyg_homophily(d.edge_index, d.y, method="edge"), abs=1e-5)
    # PyG's node homophily counts isolated nodes as 0; these graphs have none.
    assert h["node"] == pytest.approx(pyg_homophily(d.edge_index, d.y, method="node"), abs=1e-5)


def test_adjusted_homophily_by_hand():
    # path 0-1-2-3 with labels 0,0,1,1: edge homophily 2/3, expected 1/2
    ei = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
    h = homophily(ei, torch.tensor([0, 0, 1, 1]))
    assert h["adjusted"] == pytest.approx((2 / 3 - 1 / 2) / (1 / 2))

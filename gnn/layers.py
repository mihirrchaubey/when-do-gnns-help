"""MLP, GCN, GraphSAGE and GAT layers written directly in PyTorch.

Every layer has the signature ``forward(x, edge_index)``.
``x`` is [N, F]. ``edge_index`` is [2, E]; column (j, i) is a message j -> i.
Undirected graphs store both directions. No PyTorch Geometric code is used here.
"""
import functools

import torch
import torch.nn.functional as F
from torch import nn


def scatter_sum(src, index, n):
    """out[i] = sum of src[e] over all edges e with index[e] == i."""
    return src.new_zeros((n,) + src.shape[1:]).index_add_(0, index, src)


def cache_last(fn):
    """Reuse the result while called with the same edge_index object and n.

    The graph is fixed during training, so its edge weights are computed once.
    Assumes edge_index is not modified in place.
    """
    last = {}

    @functools.wraps(fn)
    def wrapper(edge_index, n):
        if last.get("edge_index") is not edge_index or last["n"] != n:
            last.update(edge_index=edge_index, n=n, out=fn(edge_index, n))
        return last["out"]
    return wrapper


@cache_last
def with_self_loops(edge_index, n):
    """Edge set of A + I (existing self-loops are replaced, not doubled)."""
    edge_index = edge_index[:, edge_index[0] != edge_index[1]]
    loops = torch.arange(n, device=edge_index.device).expand(2, n)
    return torch.cat([edge_index, loops], dim=1)


@cache_last
def without_self_loops(edge_index, n):
    """Edge set of A alone, for the variants with a separate self weight."""
    return edge_index[:, edge_index[0] != edge_index[1]]


def symmetric_norm(edge_index, n):
    src, dst = edge_index
    deg = scatter_sum(torch.ones(dst.numel(), dtype=torch.double, device=dst.device),
                      dst, n)  # >= 1 at both ends of every edge (undirected graph)
    return src, dst, (deg[src] * deg[dst]).rsqrt()


@cache_last
def gcn_edges(edge_index, n):
    """Edges of A + I and their GCN weights 1 / sqrt(d~_src d~_dst)."""
    return symmetric_norm(with_self_loops(edge_index, n), n)


@cache_last
def gcn_edges_no_loops(edge_index, n):
    """Edges of A and their weights 1 / sqrt(d_src d_dst)."""
    return symmetric_norm(without_self_loops(edge_index, n), n)


def edge_softmax(scores, index, n):
    """Softmax of [E, H] scores over the incoming edges of each target node."""
    idx = index.view(-1, 1).expand_as(scores)
    # Subtracting each group's max avoids overflow and does not change the result.
    top = scores.new_full((n, scores.size(1)), float("-inf"))
    top = top.scatter_reduce(0, idx, scores.detach(), reduce="amax")
    exp = (scores - top[index]).exp()
    return exp / scatter_sum(exp, index, n)[index]


def make_self_weight(in_dim, out_dim):
    weight = nn.Parameter(torch.empty(in_dim, out_dim))
    nn.init.xavier_uniform_(weight)
    return weight


class MLPLayer(nn.Module):
    """h_i' = W h_i + b. Ignores the graph."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, edge_index=None):
        return x @ self.weight + self.bias


class GCNLayer(nn.Module):
    """H' = D~^{-1/2} (A + I) D~^{-1/2} H W + b.

    separate_self=True: H' = H W_self + D^{-1/2} A D^{-1/2} H W + b.
    """

    def __init__(self, in_dim, out_dim, separate_self=False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.weight)
        self.weight_self = make_self_weight(in_dim, out_dim) if separate_self else None

    def forward(self, x, edge_index):
        n = x.size(0)
        edges = gcn_edges if self.weight_self is None else gcn_edges_no_loops
        src, dst, norm = edges(edge_index, n)
        h = x @ self.weight
        out = scatter_sum(norm.to(x.dtype).view(-1, 1) * h[src], dst, n)
        if self.weight_self is not None:
            out = out + x @ self.weight_self
        return out + self.bias


class SAGELayer(nn.Module):
    """h_i' = W_self h_i + W_neigh mean_{j in N(i)} h_j + b (mean aggregator)."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.weight_self = nn.Parameter(torch.empty(in_dim, out_dim))
        self.weight_neigh = nn.Parameter(torch.empty(in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.weight_self)
        nn.init.xavier_uniform_(self.weight_neigh)

    def forward(self, x, edge_index):
        n = x.size(0)
        src, dst = edge_index
        deg = scatter_sum(torch.ones_like(dst, dtype=x.dtype), dst, n)
        # clamp: a node without neighbours gets a zero neighbour mean
        mean = scatter_sum(x[src], dst, n) / deg.clamp(min=1).view(-1, 1)
        return x @ self.weight_self + mean @ self.weight_neigh + self.bias


class GATLayer(nn.Module):
    """h_i' = sum_{j in N(i) + i} alpha_ij W h_j, for each of ``heads`` heads.

    alpha_ij = softmax_j( LeakyReLU( a_src . W h_j + a_dst . W h_i ) )
    Heads are concatenated (``concat=True``) or averaged.
    separate_self=True: the sum and softmax run over N(i) only, and W_self h_i is added.
    """

    def __init__(self, in_dim, out_dim, heads=1, concat=True, attn_dropout=0.0,
                 negative_slope=0.2, separate_self=False):
        super().__init__()
        self.heads, self.out_dim, self.concat = heads, out_dim, concat
        self.attn_dropout, self.negative_slope = attn_dropout, negative_slope
        self.weight = nn.Parameter(torch.empty(in_dim, heads * out_dim))
        self.att_src = nn.Parameter(torch.empty(1, heads, out_dim))
        self.att_dst = nn.Parameter(torch.empty(1, heads, out_dim))
        self.bias = nn.Parameter(torch.zeros(heads * out_dim if concat else out_dim))
        for p in (self.weight, self.att_src, self.att_dst):
            nn.init.xavier_uniform_(p)
        self.weight_self = (make_self_weight(in_dim, self.bias.numel())
                            if separate_self else None)

    def forward(self, x, edge_index):
        n = x.size(0)
        edges = with_self_loops if self.weight_self is None else without_self_loops
        src, dst = edges(edge_index, n)
        h = (x @ self.weight).view(n, self.heads, self.out_dim)
        # a^T [W h_i || W h_j] splits into one term per endpoint.
        score_src = (h * self.att_src).sum(-1)
        score_dst = (h * self.att_dst).sum(-1)
        e = F.leaky_relu(score_src[src] + score_dst[dst], self.negative_slope)
        alpha = edge_softmax(e, dst, n)
        alpha = F.dropout(alpha, self.attn_dropout, self.training)
        out = scatter_sum(alpha.unsqueeze(-1) * h[src], dst, n)
        out = out.flatten(1) if self.concat else out.mean(1)
        if self.weight_self is not None:
            out = out + x @ self.weight_self
        return out + self.bias

# Study guide

Notation: node features are the rows of `H` (shape [N, F]), `A` is the adjacency
matrix, `N(i)` the neighbours of node i, `d_i` the number of neighbours. In the code
`edge_index` has shape [2, E], and each column `(src, dst)` is one message
`src -> dst`. An undirected edge is stored as two columns.

All layers are in [gnn/layers.py](gnn/layers.py). They follow one pattern:
**transform** the features, **gather** the source features per edge, **weight** them,
and **sum** them at the target with `scatter_sum`. Only the weighting differs.

| Layer | Weight of neighbour j in node i's update | Learned? | Own features |
|---|---|---|---|
| MLP | 0 | - | the only input |
| GCN | 1 / sqrt((d_i+1)(d_j+1)) | no, fixed by degrees | mixed in through a self-loop, same `W` |
| GraphSAGE (mean) | 1 / d_i | no | separate matrix `W_self` |
| GAT | attention `alpha_ij` | yes, from features | mixed in through a self-loop, same `W` |

## 1. MLP: `MLPLayer`

    h_i' = W h_i + b

| Equation | Code |
|---|---|
| `W h_i + b` for all i | `x @ self.weight + self.bias` |

The graph is never read, so this is the baseline that shows what the features alone
can do. Rows are nodes, so `W` multiplies from the right.

## 2. GCN: `GCNLayer`

    H' = D~^(-1/2) A~ D~^(-1/2) H W + b,   A~ = A + I,   D~ = degree matrix of A~

For one node: `h_i' = sum over j in N(i) and i of  W h_j / sqrt(d~_i d~_j)  + b`,
where `d~_i = d_i + 1`.

| Equation | Code |
|---|---|
| `A + I` | `with_self_loops(edge_index, n)`, called by `gcn_edges` |
| `d~_i` | `deg = scatter_sum(torch.ones(...), dst, n)` in `gcn_edges` |
| `1 / sqrt(d~_i d~_j)` | `(deg[src] * deg[dst]).rsqrt()` in `gcn_edges` |
| `H W` | `h = x @ self.weight` |
| sum over neighbours | `scatter_sum(norm.to(x.dtype).view(-1, 1) * h[src], dst, n)` |

`gcn_edges` is cached, because the graph and so its weights never change in training.
No dense N x N matrix is built; the sum runs over the edge list, so the cost grows
with the number of edges.

## 3. GraphSAGE, mean aggregator: `SAGELayer`

    h_i' = W_self h_i + W_neigh * mean over j in N(i) of h_j + b

| Equation | Code |
|---|---|
| sum of neighbours | `scatter_sum(x[src], dst, n)` |
| divide by `d_i` | `/ deg.clamp(min=1).view(-1, 1)` |
| the two matrices | `x @ self.weight_self + mean @ self.weight_neigh` |

The paper concatenates `[h_i, mean]` and applies one matrix. Splitting that matrix into
two blocks gives exactly this sum. The clamp gives isolated nodes a zero neighbour mean
instead of a division by zero. We use all neighbours, not the paper's neighbour
sampling, and skip its L2 normalization of the outputs.

## 4. GAT: `GATLayer`

    e_ij     = LeakyReLU( a_src . W h_j + a_dst . W h_i )
    alpha_ij = exp(e_ij) / sum over k in N(i) and i of exp(e_ik)
    h_i'     = sum over j in N(i) and i of alpha_ij W h_j

| Equation | Code |
|---|---|
| `W h`, split into heads | `(x @ self.weight).view(n, heads, out_dim)` |
| `a_src . W h_j` and `a_dst . W h_i` | `score_src`, `score_dst` |
| `e_ij` | `F.leaky_relu(score_src[src] + score_dst[dst], 0.2)` |
| softmax over i's neighbourhood | `edge_softmax(e, dst, n)` |
| weighted sum | `scatter_sum(alpha.unsqueeze(-1) * h[src], dst, n)` |
| join heads | `flatten(1)` (hidden layer) or `mean(1)` |

The paper writes `a . [W h_i || W h_j]`. A dot product with a concatenation is the sum
of two dot products, so each node's half is computed once and looked up per edge.
`edge_softmax` subtracts the largest score of each neighbourhood first, which prevents
overflow without changing the result.

## 5. How the layers are used and checked

- `Net` in [gnn/models.py](gnn/models.py): dropout -> layer -> activation, then dropout
  -> output layer. Two layers, so each node sees neighbours up to two hops away. Hidden
  width is 64 for every model (GAT: 8 heads of 8, and one output head). GAT uses ELU as
  in its paper; the others use ReLU.
- [tests/test_layers.py](tests/test_layers.py) copies our weights into the PyG layer and
  compares outputs **and gradients**, on a random graph with an isolated node and on
  Cora. Layers are compared without dropout.


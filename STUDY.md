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

## 5. Separate self weight: `separate_self=True`

These variants (`GCN-sep`, `GAT-sep`) test whether mixing a node with its neighbours
explains the Roman-empire result. Two things change: the self-loop is removed, and the
node's own features get their own matrix, as in GraphSAGE.

    GCN-sep:  H'   = H W_self + D^(-1/2) A D^(-1/2) H W + b
    GAT-sep:  h_i' = W_self h_i + sum over j in N(i) of alpha_ij W h_j + b

| Equation | Code |
|---|---|
| neighbours only, no self-loop | `without_self_loops(edge_index, n)` |
| GCN weights from the plain degrees `d_i` | `gcn_edges_no_loops` |
| GAT softmax over N(i) only | same code as GAT, on the edges without loops |
| `W_self h_i` | `out + x @ self.weight_self` |

The variants have more parameters than the originals, because of `W_self`. A better
score could in principle come from that alone.

## 6. How the layers are used and checked

- `Net` in [gnn/models.py](gnn/models.py): dropout -> layer -> activation, then dropout
  -> output layer. Two layers, so each node sees neighbours up to two hops away. Hidden
  width is 64 for every model (GAT: 8 heads of 8, and one output head). GAT uses ELU as
  in its paper; the others use ReLU.
- [tests/test_layers.py](tests/test_layers.py) copies our weights into the PyG layer and
  compares outputs **and gradients**, on a random graph with an isolated node and on
  Cora. Layers are compared without dropout. The `-sep` variants are compared with a PyG
  layer without self-loops plus a bias-free linear map.
- [tests/test_training.py](tests/test_training.py) checks that a seed gives the same
  result twice, and that saved results still come out of the current code.

## 7. Fifteen likely interview questions

**1. What does message passing mean?**
Each node builds a message from each neighbour, combines the messages with an
order-independent function (sum, mean, attention-weighted sum), and updates its own
vector. After k layers a node depends on its k-hop neighbourhood.

**2. Why must the aggregation be permutation invariant?**
Neighbours have no natural order. If the output changed when nodes were renumbered, the
model would learn from arbitrary ids. A sum over `edge_index` does not depend on the
order of its columns. The full layer is permutation *equivariant*: renumbering the nodes
renumbers the outputs in the same way.

**3. Why does GCN add self-loops and normalize by degree?**
Without self-loops a node's update ignores its own features. Without normalization, high
degree nodes get large vectors, and scales grow with each layer. The symmetric form
`D~^(-1/2) A~ D~^(-1/2)` has eigenvalues in (-1, 1], so repeated use does not blow up.

**4. Where does the GCN formula come from?**
From spectral graph convolution: a filter on the Laplacian's eigenvalues, approximated by
a first-order polynomial of the Laplacian, so no eigendecomposition is needed. Kipf and
Welling then merge the two coefficients into one and replace `I + D^(-1/2) A D^(-1/2)`
by the version with self-loops, for numerical stability.

**5. What is the key difference between GCN and GraphSAGE here?**
GCN applies the same `W` to a node and its neighbours and then mixes them. GraphSAGE has
a separate `W_self`, so it can keep a node's own features apart from its neighbours', or
ignore the neighbours by setting `W_neigh` to zero. A GraphSAGE layer therefore contains
the MLP layer as a special case; a GCN layer does not. We tested whether this matters by
giving GCN its own `W_self` (GCN-sep, section 5): on Roman-empire it went from 50.7% to
80.5%, but on Cora it fell from 82.5% to 80.8%.

**6. How does GAT differ from GCN?**
GCN's edge weights are fixed by the degrees. GAT computes them from the features of both
endpoints and normalizes with a softmax over the neighbourhood. The weights are positive
and sum to 1, so a single head can down-weight a neighbour but never subtract it.

**7. What is a known weakness of GAT's attention?**
It is "static": the score is a LeakyReLU of (a term from j) + (a term from i). The
LeakyReLU is monotonic, so within one head the ranking of neighbours by score is the same
for every target node i. GATv2 applies the nonlinearity before the attention vector to
fix this.

**8. What is homophily, and why use the adjusted version?**
Edge homophily is the share of edges that join same-class nodes. It is hard to compare
across datasets, because with few or unbalanced classes many edges match by chance.
Adjusted homophily subtracts the match rate expected from class degrees alone and
rescales, so 0 means "no more than chance" and 1 means "always". The code is
`homophily` in [gnn/data.py](gnn/data.py).

**9. Does low homophily mean GNNs fail?**
Not by itself. What matters is whether the neighbours are *informative*. If class A nodes
always link to class B nodes, homophily is 0 but the neighbourhood identifies the class
exactly. The architecture also matters. On Roman-empire (edge homophily 0.05) GraphSAGE
beat the MLP by 13.0 points while GCN lost by 15.4 and GAT by 12.8. Adding a separate self
weight turned those losses into gains of 14.4 and 13.1. This idea is from Zhu et al. (2020),
and Platonov et al. (2023) already showed it for GAT on this dataset. Their plain GCN and
GAT also beat their MLP-like baseline, most likely because, unlike ours, they have skip connections
and layer normalization. See sections 5 and 6 of
[REPORT.md](REPORT.md).

**10. How did you avoid leaking test data?**
Hyperparameters and the stopping epoch use validation nodes only. `run.py` deletes the
test accuracy of every tuning run, so it is not even stored. Tuning seeds differ from
evaluation seeds. On Roman-empire each of the ten splits is tuned separately, because a
validation node of one split can be a test node of another.

**11. This is transductive learning. What does that mean?**
The whole graph, including test nodes' features and edges, is visible in training; only
test *labels* are hidden. In the inductive setting test nodes are unseen. All four layers
could run on new nodes, since no weight is tied to a particular node, but we did not test
that.

**12. What does the standard deviation in your table measure?**
On Cora, CiteSeer and PubMed the split is fixed, so it only covers initialization and
dropout. On Roman-empire each seed also has its own split and its own tuned
configuration. Neither covers the choice of dataset. It is the spread of single runs, not
the uncertainty of the mean, which is smaller by a factor of about sqrt(10).

**13. What is over-smoothing?**
Each GCN layer averages over neighbours. Repeating the averaging pulls the vectors in a
connected component towards a common direction, so nodes become hard to tell apart. The
Dirichlet energy `trace(H^T L H)` measures how much vectors differ across edges.
Over-smoothing is only one cause of poor deep GCNs; vanishing gradients and harder
optimization are others, and low *training* accuracy points to those. In our Cora runs,
going from 2 to 4 layers fits over-smoothing (training accuracy stays near 100%), but at
16 layers training accuracy is only 18%, so those networks mainly failed to train.

**14. Why does the number of zero eigenvalues of the Laplacian equal the number of
connected components?**
`x^T L x = sum over edges of (x_i/sqrt(d_i) - x_j/sqrt(d_j))^2`. It is zero only if
`x_i/sqrt(d_i)` is constant along every edge, so constant on each component. Each component
gives one free constant, hence one independent eigenvector with eigenvalue 0. On Cora,
`depth.py` finds 78 of each.

**15. What is the cost of a layer, and how would you scale it?**
For GCN with input width F and output width F', about O(N F F') for the transform and
O(E F') for the sum. We train on the full graph at once, so memory grows with the graph.
For larger graphs: sample neighbours (GraphSAGE), sample subgraphs (Cluster-GCN,
GraphSAINT), or propagate features once in advance and train an MLP on them (SGC, SIGN).

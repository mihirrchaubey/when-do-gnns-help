# When do graph neural networks help?

## 1. Question

A graph neural network (GNN) classifies a node from its own features and those of its
neighbours. A multilayer perceptron (MLP) uses the node's own features only. When is the
graph worth using? A common answer is *homophily*: GNNs should help when linked nodes
tend to share a class. This is known to be incomplete [5, 6]. We test it on four datasets by comparing each dataset's
homophily with the accuracy GNNs gain over an MLP.

## 2. Method

**Data.** Cora, CiteSeer and PubMed are citation networks: nodes are papers, classes are
topics. We use the public split, with 20 training nodes per class, 500 validation and
1,000 test nodes. In Roman-empire [5], nodes are the words of a Wikipedia article, edges join
words that are adjacent or syntactically linked, and classes are syntactic roles. We use
its ten standard splits (50% / 25% / 25%).

**Models.** MLP, GCN [1], GraphSAGE [2] (mean aggregator) and GAT [3], written from scratch in
PyTorch. In tests, our three GNN layers match PyTorch Geometric's in outputs and
gradients. All four models are the same two-layer network with hidden width 64 (GAT: 8
heads of 8); only the layer changes. We add no residual connections or normalization
layers.

**Tuning.** Every model gets the same 12 configurations: learning rate {0.01, 0.003},
dropout {0.2, 0.6}, weight decay {0, 0.0005, 0.005}. The configuration with the best
validation accuracy wins. On the citation networks each configuration is averaged over
three seeds that are not used in the evaluation. On Roman-empire each split is tuned
separately with one seed, because a validation node of one split can be a test node of
another. Training uses Adam for at most 1,000 epochs, and stops after 100 epochs without
improvement on validation data. Test accuracy is computed once per final run, at the best
validation epoch.

**Homophily.** *Edge homophily* is the share of edges that join nodes of the same class.
*Adjusted homophily* corrects it for the matches expected by chance given the class
degrees: 0 means chance level, 1 means every edge matches. It uses all labels, so it
describes the datasets and plays no part in training.

## 3. Results

Test accuracy (%), mean ± sample standard deviation over 10 seeds:

| Dataset | MLP | GCN | GraphSAGE | GAT |
|---|---|---|---|---|
| Cora | 60.83 ± 0.91 | 82.51 ± 0.71 | 81.41 ± 0.35 | 82.76 ± 0.47 |
| CiteSeer | 61.38 ± 0.98 | 71.42 ± 0.45 | 71.43 ± 0.99 | 70.94 ± 1.70 |
| PubMed | 73.66 ± 0.55 | 78.40 ± 0.26 | 77.47 ± 0.40 | 77.63 ± 0.51 |
| Roman-empire | 66.10 ± 0.51 | 50.73 ± 0.48 | 79.07 ± 0.53 | 53.26 ± 1.36 |

Homophily, and gain over the MLP in percentage points:

| Dataset | Edge homophily | Adjusted homophily | GCN | GraphSAGE | GAT |
|---|---|---|---|---|---|
| Cora | 0.810 | 0.771 | +21.68 | +20.58 | +21.93 |
| CiteSeer | 0.736 | 0.671 | +10.04 | +10.05 | +9.56 |
| PubMed | 0.802 | 0.686 | +4.74 | +3.81 | +3.97 |
| Roman-empire | 0.047 | -0.047 | -15.37 | +12.98 | -12.83 |

![Gain over the MLP for each dataset](figures/homophily_gain.png)

*Figure 1. Gain of each GNN over the MLP. Bars show ± one standard deviation of the
per-seed difference. Datasets are ordered by adjusted homophily and evenly spaced, so
horizontal distances carry no meaning.*

## 4. Analysis

**On the three homophilous datasets, every GNN beats the MLP.** The gains range from 4 to
22 points. The choice of GNN matters little there: on each dataset the three GNNs are
within 1.4 points of each other.

**Homophily does not predict the size of the gain.** CiteSeer and PubMed have almost the
same adjusted homophily (0.67 and 0.69), but GNNs gain about 10 points on CiteSeer and 4
on PubMed. Edge homophily misorders them too: PubMed's is nearly equal to Cora's, with a
gain about five times smaller. One visible difference is the baseline. The MLP already
reaches 73.7% on PubMed, against about 61% on the other two, which may leave less for the
graph to add. PubMed also has only three classes, so accuracies are not directly
comparable.

**With low homophily, the result depends on the architecture.** On Roman-empire edges
join same-class nodes slightly *less* often than chance. GCN and GAT fall 15 and 13
points below the MLP, yet GraphSAGE beats it by 13. So the neighbours do carry useful
information, but only GraphSAGE exploits it.

A likely reason is how each layer treats a node's own features. GCN and GAT apply one
weight matrix to the node and its neighbours and then average them, which blurs the
node's own signal when neighbours belong to other classes. GraphSAGE has a separate
matrix for the node itself, so it can keep that signal and use the neighbours as extra
input. Training accuracy fits this reading: GCN and GAT average 57% and 61% on their own
training nodes, below the MLP's 71%, while GraphSAGE reaches 97%. They underfit rather
than overfit. Section 5 tests this explanation.

**Answer.** In these experiments the graph helped whenever homophily was high, by an
amount homophily did not predict. When homophily was low, it helped only the model that
keeps a node's own features separate from its neighbours'.

## 5. Testing the explanation

If mixing a node with its neighbours is the problem, separating them should help GCN and
GAT on Roman-empire. We built two variants, GCN-sep and GAT-sep. They drop the self-loop
and give the node's own features their own weight matrix, as GraphSAGE does. Tuning
budget, splits and seeds are the same as before. Test accuracy (%):

| Dataset | GCN | GCN-sep | GAT | GAT-sep |
|---|---|---|---|---|
| Cora | 82.51 ± 0.71 | 80.78 ± 0.83 | 82.76 ± 0.47 | 79.55 ± 0.76 |
| CiteSeer | 71.42 ± 0.45 | 69.85 ± 0.71 | 70.94 ± 1.70 | 71.54 ± 1.09 |
| PubMed | 78.40 ± 0.26 | 78.66 ± 0.52 | 77.63 ± 0.51 | 77.62 ± 0.59 |
| Roman-empire | 50.73 ± 0.48 | 80.50 ± 0.45 | 53.26 ± 1.36 | 79.14 ± 0.42 |

**The result supports the explanation.** On Roman-empire the change adds 30 points to GCN
and 26 to GAT. Both now beat the MLP by 13-14 points and match or slightly exceed
GraphSAGE (79.07). Mean training accuracy rises from 57% to 96% for GCN and from 61% to
92% for GAT, so the underfitting largely disappears.

**It is not a free improvement.** On Cora the variants lose 1.7 points (GCN) and 3.2
(GAT), and on CiteSeer GCN loses 1.6. GAT on CiteSeer and both models on PubMed change by
less than one standard deviation. When neighbours mostly share the node's class, mixing
does little harm, and sharing one matrix may act as useful regularization with so few
labels. We did not test that.

**What the test does not show.** The variants change three things together: the self-loop,
the extra matrix, and so the number of parameters, which roughly doubles. A wider GCN with
as many parameters would be the control for the last one.

## 6. Relation to prior work

The explanation is not new. Zhu et al. [6] name ego- and neighbour-embedding separation as
a key design for heterophily, point to GraphSAGE as an example, and support it with theory
and ablations. Platonov et al. [5], who introduced Roman-empire, find that the best
standard GNNs almost always have it; there, separation raises GAT from 80.87% to 88.75%.
Our result is a small replication that adds the same test for GCN.

One result differs. In [5] plain GCN (73.69%) and GAT (80.87%) *beat* the graph-free
baseline (65.88%, close to our MLP's 66.10%), while ours fall below it. Their models add
skip connections, layer normalization and an MLP after every aggregation step, and they
report that these additions matter. Skip connections also carry a node's own features past
the mixing step, which may be why separation gains them 8 points and us 26. So "GCN and GAT
lose to the MLP" holds for plain two-layer versions, not for these methods in general.

## 7. Limitations

- **Four datasets, one of them heterophilous.** This is too few to estimate a relation
  between homophily and gain, so we report no correlation.
- **Homophily is confounded with other differences.** The citation networks have 20
  labelled nodes per class, while Roman-empire trains on half its nodes. Domain, features
  and number of classes differ too.
- **Small, shared setup.** Two layers, width 64, 12 configurations, no residual
  connections or normalization. Deeper or better tuned models could change the numbers,
  especially on Roman-empire, where the selected dropout was always the lowest offered.
- **Epoch cap.** On Roman-empire, 8 of the 40 final runs reached the 1,000-epoch limit
  (5 GCN, 2 GAT, 1 GraphSAGE). Rerunning these with a limit of 4,000 changed accuracy by
  at most 0.3 points for GCN, 1.8 for GAT and 0 for GraphSAGE. The table keeps the
  original runs. One GCN-sep and one GAT-sep run also reached the limit and were
  not rerun.
- **What the deviations cover.** On the citation networks the split is fixed, so they
  reflect initialization and dropout only, not the choice of split. Their seeds are also
  unrelated between models, so pairing them by seed there is arbitrary.
- **Homophily is one summary of a graph.** It says whether neighbours share a class, not
  whether they are informative, which is what Roman-empire shows to matter.

## References

1. T. N. Kipf, M. Welling. [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907). ICLR 2017.
2. W. L. Hamilton, R. Ying, J. Leskovec. [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216). NeurIPS 2017.
3. P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, Y. Bengio. [Graph Attention Networks](https://arxiv.org/abs/1710.10903). ICLR 2018.
4. Q. Li, Z. Han, X.-M. Wu. [Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning](https://doi.org/10.1609/aaai.v32i1.11604). AAAI 2018.
5. O. Platonov, D. Kuznedelev, M. Diskin, A. Babenko, L. Prokhorenkova. [A Critical Look at the Evaluation of GNNs under Heterophily: Are We Really Making Progress?](https://arxiv.org/abs/2302.11640) ICLR 2023.
6. J. Zhu, Y. Yan, L. Zhao, M. Heimann, L. Akoglu, D. Koutra. [Beyond Homophily in Graph Neural Networks: Current Limitations and Effective Designs](https://arxiv.org/abs/2006.11468). NeurIPS 2020.
7. C. Cai, Y. Wang. [A Note on Over-Smoothing for Graph Neural Networks](https://arxiv.org/abs/2006.13318). arXiv:2006.13318, 2020.

## Appendix: spectrum and depth on Cora

**Spectrum.** For the normalized Laplacian `L = I - D^(-1/2) A D^(-1/2)`, the number of
zero eigenvalues should equal the number of connected components. On Cora both are 78.
The zeros are below 1e-14 and the next eigenvalue is 0.0048, so the count does not depend
on the tolerance. The version with self-loops, which GCN uses, also has 78.

**Depth.** We trained GCNs with 2, 4, 8 and 16 layers over 10 seeds, using the
configuration selected for 2 layers. The Dirichlet energy `E = trace(H^T L H)`, with the
self-loop Laplacian as in [7], measures how much linked nodes differ at the last hidden layer.
Dividing by `‖H‖²` removes the effect of scale.

| Layers | Test acc (%) | Train acc (%) | E | E / ‖H‖² |
|---|---|---|---|---|
| 2 | 82.51 ± 0.71 | 99.71 ± 0.60 | 156 ± 31 | 0.0597 ± 0.0017 |
| 4 | 78.58 ± 1.22 | 99.50 ± 1.35 | 1730 ± 250 | 0.0214 ± 0.003 |
| 8 | 51.58 ± 19.38 | 67.71 ± 33.33 | 7900 ± 7100 | 0.0287 ± 0.021 |
| 16 | 22.49 ± 4.38 | 18.21 ± 2.08 | 103 ± 59 | 0.0455 ± 0.021 |

![Accuracy and normalized Dirichlet energy by depth](figures/depth.png)

*Figure 2. Line: mean. Dots: the 10 seeds.*

Accuracy falls with depth, but energy does not fall steadily, contrary to the simple
over-smoothing account [4, 7]. From 2 to 4 layers the pattern fits over-smoothing: normalized
energy drops by about two thirds and test accuracy by 4 points, while training accuracy
stays near 100%. Beyond that, training itself fails. All 16-layer runs stay at 14-21%
training accuracy, where chance is 14%. At 8 layers, the two seeds with the highest
energy (0.055 and 0.079) are the two that barely trained (19% and 15%); the other eight
lie between 0.014 and 0.023. The higher mean energy of deep models thus comes largely
from networks that did not learn. This experiment cannot separate over-smoothing from
optimization failure at 8 and 16 layers; Li et al. [4] also note that deep GCNs are hard
to train. Tuning each depth, or adding residual
connections, would be the next step.

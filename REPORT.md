# When do graph neural networks help?

## 1. Question

A graph neural network (GNN) classifies a node from its own features and those of its
neighbours. A multilayer perceptron (MLP) uses the node's own features only. When is the
graph worth using? A common answer is *homophily*: GNNs should help when linked nodes
tend to share a class. We test this on four datasets by comparing each dataset's
homophily with the accuracy GNNs gain over an MLP.

## 2. Method

**Data.** Cora, CiteSeer and PubMed are citation networks: nodes are papers, classes are
topics. We use the public split, with 20 training nodes per class, 500 validation and
1,000 test nodes. In Roman-empire, nodes are the words of a Wikipedia article, edges join
words that are adjacent or syntactically linked, and classes are syntactic roles. We use
its ten standard splits (50% / 25% / 25%).

**Models.** MLP, GCN, GraphSAGE (mean aggregator) and GAT, written from scratch in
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


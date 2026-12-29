# When do graph neural networks help?

A small, reproducible comparison of an MLP with three graph neural networks (GCN,
GraphSAGE, GAT) on four node-classification datasets. The layers are written from
scratch in PyTorch; PyTorch Geometric only loads the data and checks the layers.

- [REPORT.md](REPORT.md): question, method, results, analysis, limitations
- [STUDY.md](STUDY.md): each equation mapped to the code, plus interview questions

## Results

Test accuracy (%), mean ± sample standard deviation over 10 seeds. Hyperparameters
were chosen on validation data only, with the same budget for every model.

<!-- results:start -->
| Dataset | MLP | GCN | GraphSAGE | GAT |
|---|---|---|---|---|
| Cora | 60.83 ± 0.91 | 82.51 ± 0.71 | 81.41 ± 0.35 | 82.76 ± 0.47 |
<!-- results:end -->

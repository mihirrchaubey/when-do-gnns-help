# When do graph neural networks help?

A small, reproducible comparison of an MLP with three graph neural networks (GCN,
GraphSAGE, GAT) on four node-classification datasets. The layers are written from
scratch in PyTorch; PyTorch Geometric only loads the data and checks the layers.

- [REPORT.md](REPORT.md) ([PDF](REPORT.pdf), built by `make_pdf.py`): question, method, results, analysis, limitations
- [STUDY.md](STUDY.md): each equation mapped to the code, plus interview questions

## Results

Test accuracy (%), mean ± sample standard deviation over 10 seeds. Hyperparameters
were chosen on validation data only, with the same budget for every model.

<!-- results:start -->
| Dataset | MLP | GCN | GraphSAGE | GAT |
|---|---|---|---|---|
| Cora | 60.83 ± 0.91 | 82.51 ± 0.71 | 81.41 ± 0.35 | 82.76 ± 0.47 |
| CiteSeer | 61.38 ± 0.98 | 71.42 ± 0.45 | 71.43 ± 0.99 | 70.94 ± 1.70 |
| PubMed | 73.66 ± 0.55 | 78.40 ± 0.26 | 77.47 ± 0.40 | 77.63 ± 0.51 |
| Roman-empire | 66.10 ± 0.51 | 50.73 ± 0.48 | 79.07 ± 0.53 | 53.26 ± 1.36 |
<!-- results:end -->

GNNs beat the MLP on all three homophilous citation networks. On heterophilous
Roman-empire only GraphSAGE does; GCN and GAT fall well below the MLP.

To test why, we gave GCN and GAT a separate weight matrix for the node's own features
("-sep"), with the same tuning budget, splits and seeds:

<!-- variants:start -->
| Dataset | GCN | GCN-sep | GAT | GAT-sep |
|---|---|---|---|---|
| Cora | 82.51 ± 0.71 | 80.78 ± 0.83 | 82.76 ± 0.47 | 79.55 ± 0.76 |
| CiteSeer | 71.42 ± 0.45 | 69.85 ± 0.71 | 70.94 ± 1.70 | 71.54 ± 1.09 |
| PubMed | 78.40 ± 0.26 | 78.66 ± 0.52 | 77.63 ± 0.51 | 77.62 ± 0.59 |
| Roman-empire | 50.73 ± 0.48 | 80.50 ± 0.45 | 53.26 ± 1.36 | 79.14 ± 0.42 |
<!-- variants:end -->

This supports the explanation: on Roman-empire the change adds 30 points to GCN and 26 to
GAT, enough to beat the MLP. It lowers accuracy on Cora, so it is not always better. The
idea comes from earlier work; see sections 5 and 6 of the report.

Full tables, including homophily and the chosen hyperparameters:
[results/summary.md](results/summary.md).

## Reproduce

Tested on Ubuntu 24.04 (WSL2), Python 3.12, PyTorch 2.10.0 (CUDA 12.8), PyTorch
Geometric 2.8.1, RTX 4060 Laptop GPU with 8 GB. It also runs without a GPU, more slowly.
PyTorch is pinned because PyG 2.8.1 fails to import with PyTorch 2.16.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt   # exact versions: requirements.lock.txt

.venv/bin/python -m pytest -q        # layers against PyG, homophily, determinism
./run_all.sh Cora                    # one dataset
./run_all.sh                         # all four datasets
./run_variants.sh                    # GCN and GAT with a separate self weight
.venv/bin/python summarize.py        # tables and figure from the saved runs
.venv/bin/python cap_check.py GCN    # epoch-cap check (also GAT, GraphSAGE)

for d in 2 4 8 16; do .venv/bin/python depth.py --train $d; done   # GCN depth on Cora
.venv/bin/python depth.py            # Laplacian check, depth table and figure
```

All four datasets took about 65 minutes in total with four parallel processes. Data is downloaded to `data/` on first use. `run.py` skips any model that already has a
result file, so to rerun one, delete `results/<dataset>/<model>.json` first. Repeating a
run on the same machine gives identical numbers; other hardware can differ slightly.

## Files

| Path | Content |
|---|---|
| `gnn/layers.py` | MLP, GCN, GraphSAGE and GAT layers |
| `gnn/models.py` | the shared two-layer network |
| `gnn/data.py` | dataset loading, homophily |
| `gnn/train.py` | training loop with early stopping |
| `run_variants.sh` | the separate-self-weight experiment |
| `run.py`, `run_all.sh` | tuning and 10-seed evaluation |
| `summarize.py` | tables and main figure |
| `cap_check.py` | reruns epoch-capped runs with a higher cap |
| `depth.py` | Laplacian spectrum check and GCN depth experiment on Cora |
| `results/<dataset>/<model>.json` | every run, tuning included |

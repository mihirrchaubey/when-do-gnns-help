#!/bin/sh
# Tune and evaluate every model on the given datasets (default: all four), four
# processes at a time (about 1 GB RAM each; set JOBS=1 or 2 on smaller machines).
#   ./run_all.sh Cora
#   ./run_all.sh
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=2
[ $# -eq 0 ] && set -- Cora CiteSeer PubMed Roman-empire
for d in "$@"; do
  for m in GAT GraphSAGE GCN MLP; do echo "--dataset $d --model $m"; done
done | xargs -P "${JOBS:-4}" -L 1 .venv/bin/python run.py

#!/bin/sh
# GCN and GAT with a separate self weight, on all four datasets. Roman-empire is cut
# into groups of splits so that four processes stay busy.
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=2
{
  for m in GAT-sep GCN-sep; do
    for s in "0 1" "2 3" "4 5" "6 7" "8 9"; do
      echo "--dataset Roman-empire --model $m --splits $s"
    done
  done
  for d in PubMed CiteSeer Cora; do
    for m in GAT-sep GCN-sep; do echo "--dataset $d --model $m"; done
  done
} | xargs -P "${JOBS:-4}" -L 1 .venv/bin/python run.py &&
  .venv/bin/python run.py --dataset Roman-empire --model GCN-sep --model GAT-sep --merge

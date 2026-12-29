"""Tune on validation data, then evaluate over 10 seeds. Resumable.

    python run.py --dataset Cora [--dataset CiteSeer ...] [--model GCN ...]

Writes results/<dataset>/<model>.json (every run, tuning included). Models may be
run as separate processes at the same time. On Roman-empire the ten splits are
independent, so --splits 0 1 2 runs some of them into a part file, and --merge joins
the parts of a model once all ten are there.
"""
import argparse
import itertools
import json
import time
from pathlib import Path

from gnn.data import DATASETS, load, num_splits
from gnn.models import MODELS, VARIANTS
from gnn.train import device, train_once

# The same 12 configurations for every model.
GRID = [dict(lr=lr, dropout=dr, weight_decay=wd) for lr, dr, wd in
        itertools.product([0.01, 0.003], [0.2, 0.6], [0.0, 5e-4, 5e-3])]
TUNE_SEEDS = [100, 101, 102]  # disjoint from the evaluation seeds
EVAL_SEEDS = list(range(10))


def tune(data, kind, split, seeds):
    """Mean validation accuracy per configuration; validation loss breaks ties."""
    trials = []
    for cfg in GRID:
        runs = [train_once(data, kind, cfg, s, split) for s in seeds]
        for r in runs:
            r.pop("test_acc")  # never stored for tuning runs, so it cannot be used
        trials.append({"cfg": cfg, "runs": runs,
                       "val_acc": sum(r["val_acc"] for r in runs) / len(runs),
                       "val_loss": sum(r["val_loss"] for r in runs) / len(runs)})
    best = max(trials, key=lambda t: (t["val_acc"], -t["val_loss"]))
    return best["cfg"], trials


def run_model(data, kind, splits=None):
    """One fixed split: tune once with 3 seeds, then evaluate 10 seeds.

    Ten splits (Roman-empire): seed i uses split i and is tuned on split i's own
    validation nodes. Sharing one configuration across splits would leak, because
    a validation node of one split can be a test node of another.
    """
    t0 = time.time()
    tuning, final = [], []
    if num_splits(data) == 1:
        cfg, trials = tune(data, kind, 0, TUNE_SEEDS)
        tuning.append({"split": 0, "chosen": cfg, "trials": trials})
        final = [dict(train_once(data, kind, cfg, s), cfg=cfg) for s in EVAL_SEEDS]
    else:
        for s in splits or EVAL_SEEDS:
            cfg, trials = tune(data, kind, s, TUNE_SEEDS[:1])
            tuning.append({"split": s, "chosen": cfg, "trials": trials})
            final.append(dict(train_once(data, kind, cfg, s, split=s), cfg=cfg))
    return {"tuning": tuning, "final": final, "seconds": round(time.time() - t0, 1)}


def merge_parts(folder, kind):
    paths = sorted(folder.glob(f"{kind}.part*.json"))
    parts = [json.loads(p.read_text()) for p in paths]
    out = {k: sorted((x for p in parts for x in p[k]), key=lambda x: x["split"])
           for k in ("tuning", "final")}
    assert [r["split"] for r in out["final"]] == EVAL_SEEDS, "splits missing or repeated"
    out["seconds"] = round(sum(p["seconds"] for p in parts), 1)
    (folder / f"{kind}.json").write_text(json.dumps(out, indent=1))
    for p in paths:
        p.unlink()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", choices=DATASETS)
    ap.add_argument("--model", action="append", choices=MODELS + VARIANTS)
    ap.add_argument("--splits", type=int, nargs="+", help="Roman-empire only")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if (args.splits or args.merge) and args.dataset != ["Roman-empire"]:
        ap.error("--splits and --merge need --dataset Roman-empire")
    if args.merge:
        for kind in args.model or MODELS:
            merge_parts(Path("results/Roman-empire"), kind)
        raise SystemExit
    for name in args.dataset or DATASETS:
        data = load(name).to(device())
        for kind in args.model or MODELS:
            path = Path("results") / name / f"{kind}.json"
            if path.exists():
                print(f"{name} {kind}: already done, skipping", flush=True)
                continue
            if args.splits:
                path = path.with_name(f"{kind}.part{min(args.splits)}.json")
            res = run_model(data, kind, args.splits)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res, indent=1))
            accs = [100 * r["test_acc"] for r in res["final"]]
            print(f"{name:13s} {kind:10s} mean test {sum(accs) / len(accs):.2f}  "
                  f"({res['seconds']}s)", flush=True)

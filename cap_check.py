"""Did the 1,000-epoch cap hold back Roman-empire? Rerun only the final runs that
reached it, with the same seed, split and configuration but a cap of 4,000 epochs.

    python cap_check.py GCN      writes results/cap_check/GCN.json
"""
import json
import sys
from pathlib import Path

import gnn.train as T
from gnn.data import load

kind = sys.argv[1]
runs = json.loads(Path(f"results/Roman-empire/{kind}.json").read_text())["final"]
capped = [r for r in runs if r["epochs_run"] == T.MAX_EPOCHS]
T.MAX_EPOCHS = 4000
data = load("Roman-empire").to(T.device())
out = []
for r in capped:
    new = T.train_once(data, kind, r["cfg"], r["seed"], r["split"])
    out.append({"seed": r["seed"], "test_acc_cap_1000": r["test_acc"],
                "test_acc_cap_4000": new["test_acc"], "epochs_run": new["epochs_run"]})
    print(kind, out[-1], flush=True)
Path("results/cap_check").mkdir(exist_ok=True)
Path(f"results/cap_check/{kind}.json").write_text(json.dumps(out, indent=1))

"""Full-batch training with early stopping on validation accuracy."""
import copy
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic CUDA
import torch
import torch.nn.functional as F

from .data import masks
from .models import Net

HIDDEN = 64
torch.use_deterministic_algorithms(True)
# Only affects debugging of uninitialized reads; costs an extra GPU call per tensor.
torch.utils.deterministic.fill_uninitialized_memory = False

MAX_EPOCHS = 1000
PATIENCE = 100


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_once(data, kind, cfg, seed, split=0, num_layers=2, return_model=False):
    """Train one model. Test labels are read once, after the epoch is chosen."""
    torch.manual_seed(seed)
    train, val, test = masks(data, split)
    x, ei, y = data.x, data.edge_index, data.y
    net = Net(kind, x.size(1), HIDDEN, int(y.max()) + 1, num_layers,
              cfg["dropout"]).to(x.device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"],
                           weight_decay=cfg["weight_decay"], fused=True)
    best, best_state, best_epoch = (-1.0, float("-inf")), None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        net.train()
        opt.zero_grad()
        F.cross_entropy(net(x, ei)[train], y[train]).backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            out = net(x, ei)[val]
            acc = (out.argmax(1) == y[val]).double().mean()
            loss = F.cross_entropy(out, y[val])
        acc, loss = torch.stack([acc, loss.double()]).tolist()
        if (acc, -loss) > best:  # ties in accuracy are broken by lower loss
            best, best_epoch = (acc, -loss), epoch
            best_state = copy.deepcopy(net.state_dict())
        elif epoch - best_epoch >= PATIENCE:
            break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = net(x, ei).argmax(1)
    res = {"seed": seed, "split": split, "val_acc": best[0],
           "val_loss": -best[1],
           "test_acc": (pred[test] == y[test]).double().mean().item(),
           "train_acc": (pred[train] == y[train]).double().mean().item(),
           "best_epoch": best_epoch, "epochs_run": epoch}
    return (res, net) if return_model else res

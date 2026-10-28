"""Model, local training (with FedProx proximal term) and evaluation."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from emberfl.data import EMBER_DIM
from emberfl.metrics import binary_metrics


class MalwareMLP(nn.Module):
    """MLP over EMBER features. Outputs a single logit (malicious vs benign).

    No BatchNorm on purpose: running statistics are awkward under FedAvg/FedProx.
    """

    def __init__(self, in_dim: int = EMBER_DIM, hidden=(1024, 512, 128), dropout: float = 0.2):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def proximal_term(model: nn.Module, global_params: list[torch.Tensor]) -> torch.Tensor:
    """||w - w_global||^2 summed over all parameters."""
    return sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))


def train(model, loader, epochs: int, lr: float, device, proximal_mu: float = 0.0,
          weight_decay: float = 0.0) -> float:
    """Local training. With proximal_mu > 0 this is FedProx: loss += (mu/2)||w - w_t||^2.

    Returns the mean *task* loss (proximal term excluded) for logging.
    """
    model.to(device).train()
    # Snapshot of the global weights received from the server this round.
    global_params = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    crit = nn.BCEWithLogitsLoss()
    running, seen = 0.0, 0
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            task_loss = crit(model(xb), yb)
            loss = task_loss
            if proximal_mu > 0.0:
                loss = loss + (proximal_mu / 2.0) * proximal_term(model, global_params)
            loss.backward()
            opt.step()
            running += task_loss.item() * len(yb)
            seen += len(yb)
    return running / max(seen, 1)


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, dict[str, float]]:
    model.to(device).eval()
    crit = nn.BCEWithLogitsLoss(reduction="sum")
    total, n, logits, labels = 0.0, 0, [], []
    for xb, yb in loader:
        out = model(xb.to(device))
        total += crit(out, yb.to(device)).item()
        n += len(yb)
        logits.append(out.cpu().numpy())
        labels.append(yb.numpy())
    return total / max(n, 1), binary_metrics(np.concatenate(labels), np.concatenate(logits))

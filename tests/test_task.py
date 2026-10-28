import numpy as np
import torch

from emberfl.data import BatchLoader
from emberfl.task import MalwareMLP, proximal_term, train


def _toy_loader(n=256, d=2381, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g)
    y = (X[:, 0] > 0).float()
    return BatchLoader(X, y, np.arange(n), batch_size=64, shuffle=True)


def _dist(model, ref):
    return proximal_term(model, ref).item()


def test_forward_shape():
    assert MalwareMLP()(torch.randn(4, 2381)).shape == (4,)


def test_proximal_term_zero_at_global_and_positive_after_shift():
    m = MalwareMLP()
    ref = [p.detach().clone() for p in m.parameters()]
    assert _dist(m, ref) == 0.0
    with torch.no_grad():
        for p in m.parameters():
            p += 0.01
    assert _dist(m, ref) > 0.0


def test_larger_mu_keeps_weights_closer_to_global():
    torch.manual_seed(0)
    base = MalwareMLP()
    ref = [p.detach().clone() for p in base.parameters()]
    loader = _toy_loader()

    dists = {}
    for mu in (0.0, 50.0):
        m = MalwareMLP()
        m.load_state_dict(base.state_dict())
        torch.manual_seed(1)
        train(m, loader, epochs=2, lr=1e-3, device="cpu", proximal_mu=mu)
        dists[mu] = _dist(m, ref)
    assert dists[50.0] < dists[0.0]

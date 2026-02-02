from __future__ import annotations

from typing import Dict, Tuple

import torch

from .integrators import rollout
from .types import ObservationFn, TrajectoryBatch


def nrmse(y_hat: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mse = torch.mean((y_hat - y) ** 2)
    denom = torch.std(y) + eps
    return torch.sqrt(mse) / denom


@torch.no_grad()
def rollout_and_score(
    model, batch: TrajectoryBatch, obs_fn: ObservationFn, device: torch.device
):
    t = batch.t.to(device)
    x0 = batch.x0.to(device)
    params = batch.params.to(device)
    y = batch.y.to(device)
    x_hat = rollout(model, x0, t, params)
    y_hat = obs_fn(x_hat)
    return {
        "nrmse": nrmse(y_hat, y).item(),
        "y_hat": y_hat.cpu(),
        "x_hat": x_hat.cpu(),
    }


@torch.no_grad()
def compare_models(
    models: Dict[str, torch.nn.Module],
    batch: TrajectoryBatch,
    obs_fn: ObservationFn,
    device: torch.device,
):
    """Evaluate multiple models on a shared batch."""
    results = {}
    for name, model in models.items():
        model.eval()
        results[name] = rollout_and_score(model, batch, obs_fn, device)
    return results


def horizon_error(y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Return cumulative error over time horizon."""
    return torch.sqrt(torch.mean((y_hat - y) ** 2, dim=(-2, -1)))

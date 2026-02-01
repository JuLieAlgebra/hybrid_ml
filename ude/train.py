from __future__ import annotations

from typing import Callable, Optional

import torch
from torch import nn

from .integrators import rollout
from .types import ObservationFn, TrajectoryBatch

LossFn = Callable[[TrajectoryBatch, torch.Tensor, torch.Tensor], torch.Tensor]


def mse_loss(_: TrajectoryBatch, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.mean((y_hat - y) ** 2)


def train_epoch(
    model: nn.Module,
    loader,
    obs_fn: ObservationFn,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    extra_loss: Optional[LossFn] = None,
) -> float:
    """Generic training loop over trajectory batches. Loss is computed on trajectory rollouts."""
    model.train()
    total_loss = 0.0
    num_batches = 0
    for batch in loader:
        t = batch.t.to(device)
        x0 = batch.x0.to(device)
        params = batch.params.to(device)
        y = batch.y.to(device)
        optimizer.zero_grad()
        x_hat = rollout(model, x0, t, params)
        y_hat = obs_fn(x_hat)
        loss = mse_loss(batch, y_hat, y)
        if extra_loss is not None:
            loss = loss + extra_loss(batch, x_hat, y_hat)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        num_batches += 1
    return total_loss / max(1, num_batches)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    batch: TrajectoryBatch,
    obs_fn: ObservationFn,
    device: torch.device,
) -> torch.Tensor:
    """Return predicted observations for a single batch."""
    t = batch.t.to(device)
    x0 = batch.x0.to(device)
    params = batch.params.to(device)
    x_hat = rollout(model, x0, t, params)
    return obs_fn(x_hat)

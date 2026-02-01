from __future__ import annotations

from typing import Iterable, List, Sequence

import torch
from torch.utils.data import Dataset

from .integrators import rollout
from .types import DynamicsFn, ObservationFn, TrajectoryBatch, Tensor


def generate_batch(
    true_f: DynamicsFn,
    obs_fn: ObservationFn,
    x0: Tensor,
    params: Tensor,
    t: Tensor,
    noise_std: float = 0.0,
) -> TrajectoryBatch:
    """
    Generate a full-trajectory batch from initial states.

    Args:
        true_f: true system dynamics
        obs_fn: observation function
        x0: initial states [B, state_dim]
        params: system params [B, param_dim]
        t: time grid [T]
        noise_std: observation noise std
    """
    with torch.no_grad():
        x_true = rollout(true_f, x0, t, params)
        y = obs_fn(x_true)
        if noise_std > 0:
            y = y + noise_std * torch.randn_like(y)
    return TrajectoryBatch(t=t, x0=x0, params=params, y=y, x_true=x_true)


class TrajectoryDataset(Dataset[TrajectoryBatch]):
    """Simple dataset returning full trajectories."""

    def __init__(self, trajectories: Sequence[TrajectoryBatch]):
        self.trajectories = list(trajectories)

    def __len__(self) -> int:
        return len(self.trajectories)

    def __getitem__(self, idx: int) -> TrajectoryBatch:
        return self.trajectories[idx]


def sample_initial_conditions(
    batch_size: int,
    pos_range: tuple[float, float] = (-2.0, 2.0),
    vel_range: tuple[float, float] = (-2.0, 2.0),
    device: torch.device | None = None,
) -> Tensor:
    """Uniformly sample initial positions and velocities."""
    pos = torch.empty(batch_size, 1, device=device).uniform_(*pos_range)
    vel = torch.empty(batch_size, 1, device=device).uniform_(*vel_range)
    return torch.cat([pos, vel], dim=-1)


def sample_system_params(
    batch_size: int,
    mass_range: tuple[float, float] = (0.5, 2.0),
    spring_range: tuple[float, float] = (0.5, 2.0),
    mass_ref: float = 1.0,
    spring_ref: float = 1.0,
    device: torch.device | None = None,
) -> Tensor:
    """Uniformly sample nondimensional system parameters [m/m_ref, k/k_ref]."""
    mass = torch.empty(batch_size, 1, device=device).uniform_(*mass_range)
    spring_k = torch.empty(batch_size, 1, device=device).uniform_(*spring_range)
    mass_nd = mass / mass_ref
    spring_nd = spring_k / spring_ref
    return torch.cat([mass_nd, spring_nd], dim=-1)

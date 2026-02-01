from __future__ import annotations

from typing import Callable

import torch

from .types import DynamicsFn, Tensor


def rk4_step(f: DynamicsFn, t: Tensor, x: Tensor, dt: float, p: Tensor) -> Tensor:
    """Single fixed-step RK4 update."""
    k1 = f(t, x, p)
    k2 = f(t + 0.5 * dt, x + 0.5 * dt * k1, p)
    k3 = f(t + 0.5 * dt, x + 0.5 * dt * k2, p)
    k4 = f(t + dt, x + dt * k3, p)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def rollout(f: DynamicsFn, x0: Tensor, t: Tensor, p: Tensor) -> Tensor:
    """
    Roll out dynamics over time vector t using fixed-step RK4.

    Args:
        f: dynamics function f(t, x) -> dx
        x0: initial state [B, state_dim]
        t: time stamps [T]

    Returns:
        Tensor of shape [B, T, state_dim]
    """
    if t.ndim != 1:
        raise ValueError("t must be a 1D tensor of shape [T]")
    traj = [x0]
    x = x0
    for i in range(t.shape[0] - 1):
        dt = (t[i + 1] - t[i]).item()
        x = rk4_step(f, t[i], x, dt, p)
        traj.append(x)
    return torch.stack(traj, dim=1)

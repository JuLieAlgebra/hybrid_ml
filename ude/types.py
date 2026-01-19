"""Defines the interface for describing a System."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

Tensor = torch.Tensor


@runtime_checkable
class DynamicsFn(Protocol):
    """Callable dynamics: f(t, x) -> dx with shapes matching x."""

    def __call__(self, t: Tensor, x: Tensor) -> Tensor:
        ...


@runtime_checkable
class ObservationFn(Protocol):
    """Callable observation: observe(x) -> y."""

    def __call__(self, x: Tensor) -> Tensor:
        ...


@dataclass
class TrajectoryBatch:
    t: Tensor  # [T]
    x0: Tensor  # [B, state_dim]
    y: Tensor  # [B, T, obs_dim]
    x_true: Tensor | None = None  # [B, T, state_dim]


@dataclass
class SystemBundle:
    known_f: DynamicsFn
    true_f: DynamicsFn
    obs_fn: ObservationFn
    state_dim: int
    obs_dim: int


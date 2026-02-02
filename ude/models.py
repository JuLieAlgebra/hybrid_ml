from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from .types import DynamicsFn, Tensor


class ResidualMLP(nn.Module):
    """Small MLP used for residual dynamics."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class BlackBoxODE(nn.Module):
    """Fully learned dynamics baseline."""

    def __init__(self, state_dim: int, param_dim: int = 0, hidden: int = 64):
        super().__init__()
        self.model = ResidualMLP(
            in_dim=state_dim + param_dim, out_dim=state_dim, hidden=hidden
        )

    def forward(self, t: Tensor, x: Tensor, p: Tensor) -> Tensor:
        inputs = torch.cat([x, p], dim=-1)
        return self.model(inputs)


class UDE(nn.Module):
    """Universal Differential Equation: known dynamics + learned residual."""

    def __init__(
        self,
        known_f: DynamicsFn,
        residual_net: nn.Module,
        residual_mask: Optional[Tensor] = None,
    ):
        super().__init__()
        self.known_f = known_f
        self.residual_net = residual_net
        if residual_mask is not None:
            self.register_buffer("residual_mask", residual_mask)
        else:
            self.residual_mask = None

    def forward(self, t: Tensor, x: Tensor, p: Tensor) -> Tensor:
        """Known physics can have a time-dependence, but the modeled drag does not."""
        known_dx = self.known_f(t, x, p)
        residual = self.residual_net(torch.cat([x, p], dim=-1))
        if self.residual_mask is not None:
            residual = residual * self.residual_mask
        return known_dx + residual


class FunctionalDynamics(nn.Module):
    """
    Wrap a callable DynamicsFn as an nn.Module (no trainable parameters).
    Uses known physics of system.
    """

    def __init__(self, f: DynamicsFn):
        super().__init__()
        self.f = f

    def forward(self, t: Tensor, x: Tensor, p: Tensor) -> Tensor:
        return self.f(t, x, p)

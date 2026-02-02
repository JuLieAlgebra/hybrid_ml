from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch

from .types import DynamicsFn, ObservationFn, SystemBundle, Tensor


def observe_x(x: Tensor) -> Tensor:
    """Return position only."""
    return x[..., :1]


def observe_xv(x: Tensor) -> Tensor:
    """Return full state."""
    return x


def add_missing_term(known_f: DynamicsFn, missing: DynamicsFn) -> DynamicsFn:
    """Compose known dynamics with a missing term."""

    def composed(t: Tensor, x: Tensor, p: Tensor) -> Tensor:
        return known_f(t, x, p) + missing(t, x, p)

    return composed


def nonlinear_drag_term(a: float = 0.6, b: float = 2.0, d: float = 0.15) -> DynamicsFn:
    """Nonlinear drag applied to the acceleration component."""

    def missing(t: Tensor, x: Tensor, p: Tensor) -> Tensor:
        vel = x[..., 1]
        drag = -a * torch.tanh(b * vel) - d * vel * vel.abs()
        zeros = torch.zeros_like(vel)
        return torch.stack([zeros, drag], dim=-1)

    return missing


def sum_of_sines_forcing(
    amps: tuple[float, float] = (0.0, 0.0), freqs: tuple[float, float] = (1.0, 2.0)
) -> Callable[[Tensor], Tensor]:
    """Simple time-dependent forcing."""

    def forcing(t: Tensor) -> Tensor:
        return amps[0] * torch.sin(2 * torch.pi * freqs[0] * t) + amps[1] * torch.sin(
            2 * torch.pi * freqs[1] * t
        )

    return forcing


@dataclass
class OscillatorConfig:
    omega: float = 1.0
    zeta: float = 0.05
    forcing_amps: tuple[float, float] = (0.0, 0.0)
    forcing_freqs: tuple[float, float] = (1.0, 2.0)
    drag_a: float = 0.6
    drag_b: float = 2.0
    drag_d: float = 0.15
    mass_ref: float = 1.0
    spring_ref: float = 1.0


def build_damped_oscillator(config: Optional[OscillatorConfig] = None) -> SystemBundle:
    """Create trusted + true dynamics for a damped oscillator with nonlinear drag."""
    cfg = config or OscillatorConfig()
    forcing_fn = sum_of_sines_forcing(cfg.forcing_amps, cfg.forcing_freqs)

    def known_f(t: Tensor, x: Tensor, p: Tensor) -> Tensor:
        pos = x[..., 0]
        vel = x[..., 1]
        mass = p[..., 0] * cfg.mass_ref
        spring_k = p[..., 1] * cfg.spring_ref
        omega = torch.sqrt(spring_k / mass)
        dpos = vel
        dvel = (
            -(spring_k / mass) * pos
            - 2 * cfg.zeta * omega * vel
            + forcing_fn(t) / mass
        )
        return torch.stack([dpos, dvel], dim=-1)

    missing = nonlinear_drag_term(cfg.drag_a, cfg.drag_b, cfg.drag_d)
    true_f = add_missing_term(known_f, missing)

    return SystemBundle(
        known_f=known_f,
        true_f=true_f,
        obs_fn=observe_x,
        state_dim=2,
        obs_dim=1,
        param_dim=2,
    )

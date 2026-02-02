from __future__ import annotations

from typing import Callable, Dict

import torch

from .models import BlackBoxODE, FunctionalDynamics, ResidualMLP, UDE
from .systems import OscillatorConfig, build_damped_oscillator
from .types import SystemBundle

SystemBuilder = Callable[[OscillatorConfig | None], SystemBundle]
ModelBuilder = Callable[[SystemBundle], torch.nn.Module]


def build_partial_physics_model(system: SystemBundle) -> torch.nn.Module:
    return FunctionalDynamics(system.known_f)


def build_blackbox_model(system: SystemBundle, hidden: int = 64) -> torch.nn.Module:
    return BlackBoxODE(
        state_dim=system.state_dim, param_dim=system.param_dim, hidden=hidden
    )


def build_ude_model(system: SystemBundle, hidden: int = 64) -> torch.nn.Module:
    residual_net = ResidualMLP(
        in_dim=system.state_dim + system.param_dim,
        out_dim=system.state_dim,
        hidden=hidden,
    )
    residual_mask = torch.tensor([0.0, 1.0])  # only learn drag / acceleration
    return UDE(system.known_f, residual_net, residual_mask=residual_mask)


SYSTEMS: Dict[str, SystemBuilder] = {
    "oscillator": build_damped_oscillator,
}

MODELS: Dict[str, ModelBuilder] = {
    "partial_physics": build_partial_physics_model,
    "blackbox": build_blackbox_model,
    "ude": build_ude_model,
}

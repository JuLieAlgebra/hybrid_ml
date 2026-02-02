from __future__ import annotations

import matplotlib.pyplot as plt
import torch
import numpy as np
from pathlib import Path

from .types import Tensor


def plot_time_series(
    t: Tensor,
    y_true: Tensor,
    predictions: dict,
    path: str,
    title_extra: str = "Dampened Oscillator",
):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot(t, y_true.squeeze(-1), label="true", color="black", linewidth=2)
    for name, pred in predictions.items():
        plt.plot(t, pred.squeeze(-1), label=name)
    plt.xlabel("t")
    plt.ylabel("y")
    plt.legend()
    plt.title(f"Comparing Models Performance on {title_extra} Dynamics over Time")
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def plot_phase_portrait(
    x_true: Tensor,
    predictions: dict,
    path: str,
    title_extra: str = "Dampened Oscillator",
):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 5))
    plt.plot(x_true[..., 0], x_true[..., 1], label="true", color="black", linewidth=2)
    for name, pred in predictions.items():
        plt.plot(pred[..., 0], pred[..., 1], label=name, alpha=0.8)
    plt.xlabel("position")
    plt.ylabel("velocity")
    plt.legend()
    plt.title(f"Comparing Models Performance on {title_extra}\nPosition vs Velocity")
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def plot_missing_term(
    residual_net,
    missing_term_fn,
    path: str,
    mask: Tensor | None = None,
    params: Tensor | None = None,
    v_range=(-3, 3),
    title_extra: str = "Dampened Oscillator",
):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    v = torch.linspace(v_range[0], v_range[1], 200)
    x = torch.stack([torch.zeros_like(v), v], dim=-1)
    with torch.no_grad():
        if params is not None:
            params = params.reshape(1, -1).repeat(x.shape[0], 1)
            learned = residual_net(torch.cat([x, params], dim=-1))
        else:
            learned = residual_net(x)
        if mask is not None:
            learned = learned * mask
        learned_drag = learned[:, 1]
        true_drag = missing_term_fn(
            torch.tensor(0.0),
            x,
            params if params is not None else torch.tensor([]),
        )[:, 1]
    plt.figure(figsize=(6, 4))
    plt.plot(v, true_drag, label="true drag", color="black", linewidth=2)
    plt.plot(v, learned_drag, label="learned drag", linestyle="--")
    plt.xlabel("velocity")
    plt.ylabel("drag")
    plt.legend()
    plt.title(f"Grey-Box Learned {title_extra} Missing Dynamics")
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def plot_error_curve(
    horizons, errors, path: str, title_extra: str = "Dampened Oscillator"
):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(horizons, errors, marker="o")
    plt.xlabel("time horizon")
    plt.ylabel("RMSE")
    plt.gca().set_ylim(bottom=0)
    plt.title(
        f"Comparing Models Performance on {title_extra}\nError over Simulation Horizon"
    )
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()

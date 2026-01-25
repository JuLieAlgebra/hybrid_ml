from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from .types import Tensor


def _prepare_traj(x: Tensor) -> np.ndarray:
    if x.ndim == 3:
        x = x[0]
    return x.detach().cpu().numpy()


def _extract_trajs(
    rollouts: Dict[str, Tensor], true_rollout: Tensor | None
) -> Iterable[Tuple[str, np.ndarray]]:
    if true_rollout is None:
        if "true" not in rollouts:
            raise ValueError("Need a true rollout for the known-physics panel.")
        true_traj = _prepare_traj(rollouts["true"])
    else:
        true_traj = _prepare_traj(true_rollout)
    return [
        ("true", true_traj),
        ("partial_physics", _prepare_traj(rollouts["partial_physics"])),
        ("blackbox", _prepare_traj(rollouts["blackbox"])),
        ("ude", _prepare_traj(rollouts["ude"])),
    ]


def animate_oscillator_grid(
    t: Tensor,
    rollouts: Dict[str, Tensor],
    path: str | Path,
    true_rollout: Tensor | None = None,
    trail: int = 30,
    fps: int | None = None,
):
    """Create a 2x2 animated grid of oscillator rollouts and save as a GIF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    series = _extract_trajs(rollouts, true_rollout)
    t_cpu = t.detach().cpu().numpy()
    if t_cpu.ndim != 1:
        raise ValueError("t must be a 1D tensor of shape [T]")

    dt = float(t_cpu[1] - t_cpu[0]) if t_cpu.shape[0] > 1 else 0.05
    if fps is None:
        fps = max(5, min(60, int(round(1.0 / dt))))

    all_x = np.concatenate([traj[:, 0] for _, traj in series], axis=0)
    span = max(1e-6, np.max(all_x) - np.min(all_x))
    pad = 0.1 * span
    x_min = np.min(all_x) - pad
    x_max = np.max(all_x) + pad

    colors = {
        "true": "black",
        "partial_physics": "#1f77b4",
        "blackbox": "#ff7f0e",
        "ude": "#2ca02c",
    }

    fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharex=True, sharey=True)
    fig.suptitle("Dampened Oscillator: All Models vs True Physics", fontsize=20)
    axes = axes.ravel()

    trail_lines = []
    point_markers = []
    for ax, (name, _) in zip(axes, series):
        ax.axhline(0.0, color="#999999", linewidth=1.0, alpha=0.6)
        (trail_line,) = ax.plot([], [], color=colors.get(name, "black"), linewidth=2)
        (point_marker,) = ax.plot([], [], marker="o", color=colors.get(name, "black"))
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(-1.0, 1.0)
        ax.set_yticks([])
        ax.set_title(name)
        trail_lines.append(trail_line)
        point_markers.append(point_marker)

    time_text = fig.text(0.02, 0.98, "", ha="left", va="top")
    fig.tight_layout()

    def update(frame_idx: int):
        artists = []
        for (name, traj), trail_line, point_marker in zip(
            series, trail_lines, point_markers
        ):
            start = max(0, frame_idx - trail + 1)
            xs = traj[start : frame_idx + 1, 0]
            ys = np.zeros_like(xs)
            trail_line.set_data(xs, ys)
            point_marker.set_data([traj[frame_idx, 0]], [0.0])
            artists.extend([trail_line, point_marker])
        time_text.set_text(f"t = {t_cpu[frame_idx]:.2f}")
        artists.append(time_text)
        return artists

    anim = FuncAnimation(
        fig,
        update,
        frames=t_cpu.shape[0],
        interval=1000.0 / fps,
        blit=True,
    )

    writer = PillowWriter(fps=fps)
    anim.save(path, writer=writer)
    plt.close(fig)

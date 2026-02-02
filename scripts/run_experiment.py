from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import trange

from ude import animations, plots
from ude.data import (
    TrajectoryDataset,
    generate_batch,
    sample_initial_conditions,
    sample_system_params,
)
from ude.eval import compare_models, horizon_error
from ude.registry import MODELS, SYSTEMS
from ude.systems import OscillatorConfig, nonlinear_drag_term
from ude.train import train_epoch


def make_time_grids(
    train_horizon: float = 10.0, test_horizon: float = 20.0, dt: float = 0.05
):
    t_train = torch.arange(0.0, train_horizon + 1e-9, dt)
    t_test = torch.arange(0.0, test_horizon + 1e-9, dt)
    return t_train, t_test


def train_model(model, loader, obs_fn, device, lr: float = 1e-3, epochs: int = 200):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(device)
    for _ in trange(epochs, desc=model.__class__.__name__, leave=False):
        train_epoch(model, loader, obs_fn, optimizer, device)
    return model


def maybe_load_model(model, path: Path, device: torch.device) -> bool:
    if not path.exists():
        return False
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    return True


def save_model(model, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def parse_args():
    parser = argparse.ArgumentParser(description="Run UDE demo experiment.")
    parser.add_argument(
        "--use-saved",
        action="store_true",
        help="Load saved models from artifacts if available; otherwise retrain and save.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory for plots and saved models.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    artifacts = args.artifacts_dir
    artifacts.mkdir(exist_ok=True)
    print(f"Using {device}")

    # System setup
    mass_range = (0.5, 2.0)
    spring_range = (0.5, 2.0)
    mass_ref = 0.5 * (mass_range[0] + mass_range[1])
    spring_ref = 0.5 * (spring_range[0] + spring_range[1])
    system_cfg = OscillatorConfig(
        forcing_amps=(0.5, 0.3),
        forcing_freqs=(0.5, 1.0),
        mass_ref=mass_ref,
        spring_ref=spring_ref,
    )
    system = SYSTEMS["oscillator"](system_cfg)
    obs_fn = system.obs_fn
    missing_fn = nonlinear_drag_term(
        system_cfg.drag_a, system_cfg.drag_b, system_cfg.drag_d
    )

    # Time grids
    # Both time horizons start at t=0.0 and go to their respective horizon. Trajectories generated
    # independently.
    t_train, t_test = make_time_grids(train_horizon=10.0, test_horizon=20.0, dt=0.05)

    # Data
    train_noise = 0.01
    test_noise = 0.01
    batch_size = 256
    x0_train = sample_initial_conditions(
        batch_size=batch_size, pos_range=(-2, 2), vel_range=(-2, 2)
    )
    x0_test = sample_initial_conditions(
        batch_size=batch_size, pos_range=(-3, 3), vel_range=(-3, 3)
    )
    params_train = sample_system_params(
        batch_size=batch_size,
        mass_range=mass_range,
        spring_range=spring_range,
        mass_ref=mass_ref,
        spring_ref=spring_ref,
    )
    params_test = sample_system_params(
        batch_size=batch_size,
        mass_range=mass_range,
        spring_range=spring_range,
        mass_ref=mass_ref,
        spring_ref=spring_ref,
    )
    train_batch = generate_batch(
        system.true_f, obs_fn, x0_train, params_train, t_train, noise_std=train_noise
    )
    test_batch = generate_batch(
        system.true_f, obs_fn, x0_test, params_test, t_test, noise_std=test_noise
    )
    train_loader = DataLoader(
        TrajectoryDataset([train_batch]), batch_size=None, shuffle=False
    )

    # Models
    partial_physics = MODELS["partial_physics"](system)
    blackbox = MODELS["blackbox"](system)
    ude_model = MODELS["ude"](system)

    # Training (or load saved)
    model_dir = artifacts / "models"
    blackbox.to(device)
    if not (
        args.use_saved and maybe_load_model(blackbox, model_dir / "blackbox.pt", device)
    ):
        blackbox = train_model(
        blackbox, train_loader, obs_fn, device, lr=2e-3, epochs=400
        )
        save_model(blackbox, model_dir / "blackbox.pt")
    else:
        print("Loaded saved blackbox model.")

    ude_model.to(device)
    if not (
        args.use_saved and maybe_load_model(ude_model, model_dir / "ude.pt", device)
    ):
        ude_model = train_model(
        ude_model, train_loader, obs_fn, device, lr=2e-3, epochs=400
        )
        save_model(ude_model, model_dir / "ude.pt")
    else:
        print("Loaded saved UDE model.")

    # Evaluation
    models = {
        "partial_physics": partial_physics,
        "blackbox": blackbox,
        "ude": ude_model,
    }
    results = compare_models(models, test_batch, obs_fn, device)

    # Plot time series for a single trajectory
    t_plot = t_test
    y_true = test_batch.y[0].cpu()
    ts_predictions = {name: res["y_hat"][0] for name, res in results.items()}
    plots.plot_time_series(
        t_plot, y_true, ts_predictions, artifacts / "time_series.png"
    )

    # Animated rollouts (2x2 grid)
    if test_batch.x_true is not None:
        true_rollout = test_batch.x_true[0].cpu()
    else:
        true_rollout = None
    rollout_predictions = {name: res["x_hat"][0] for name, res in results.items()}
    animations.animate_oscillator_grid(
        t_plot,
        rollout_predictions,
        artifacts / "animations" / "oscillator_grid.gif",
        true_rollout=true_rollout,
    )

    # Phase portrait
    if test_batch.x_true is not None:
        x_true = test_batch.x_true[0].cpu()
        phase_predictions = {name: res["x_hat"][0] for name, res in results.items()}
        plots.plot_phase_portrait(
            x_true, phase_predictions, artifacts / "phase_portrait.png"
        )

    # Learned missing term curve (UDE only)
    if hasattr(ude_model, "residual_net"):
        mask = getattr(ude_model, "residual_mask", None)
        plots.plot_missing_term(
            ude_model.residual_net.cpu(),
            missing_fn,
            artifacts / "missing_term.png",
            mask=mask.cpu() if mask is not None else None,
            params=params_train.mean(dim=0).cpu(),
        )

    # Horizon error curve
    errors = []
    horizons = []
    for horizon in torch.linspace(1.0, float(t_test[-1]), steps=20):
        idx = int(horizon / (t_test[1] - t_test[0]))
        idx = min(idx, t_test.shape[0] - 1)
        pred = results["ude"]["y_hat"][:, : idx + 1]
        truth = test_batch.y[:, : idx + 1]
        errors.append(horizon_error(pred, truth).mean().item())
        horizons.append(t_test[idx].item())
    plots.plot_error_curve(horizons, errors, artifacts / "horizon_error.png")

    print("Finished. Artifacts saved to", artifacts.resolve())


if __name__ == "__main__":
    main()

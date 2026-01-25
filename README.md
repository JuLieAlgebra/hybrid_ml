# Hybrid-ML to Black Box: SciML Modeling Comparison

Lightweight, end-to-end demo of gray-box modeling with a Universal Differential Equation (UDE). We generate noisy, synthetic data from a damped oscillator with nonlinear drag, then compare three models:

1. Partial Physics: known physics of the damped oscillator *without* the drag term.
2. Black-box: neural ODE surrogate of the full dynamics.
3. UDE: partial known physics plus a learned residual term for the missing dynamics (drag).

The focus is on data efficiency and long-horizon stability rather than benchmark scores. 

## Table of Contents
- [Results](#results)
- [Quickstart](#quickstart)
- [Repository layout](#repository-layout)
- [Notes](#notes)

## Results
As you might have expected, not modeling the missing forces at all results in the worst performance, while only learning the missing drag force (instead of all forces) shows the best performance. 

![Time Series plot comparing the three models](artifacts/time_series.png)

In fact, we can see this more clearly in the phase portrait of the test data:
![Phase portrait plot comparing the three models](artifacts/phase_portrait.png)

For this simple system, we can also visualize the dynamics of the model predictions:
![Oscillator gif](artifacts/animations/oscillator_grid.gif)

## Quickstart

Ensure you have `pixi` installed and then: 

```bash
pixi install
pixi run python scripts/run_experiment.py
```

Artifacts are written to `artifacts/`: time-series overlays, phase portrait, learned drag curve, and error curves.

If you would instead like to generate the artifacts with the saved models and you can instead run 

```bash
pixi run python scripts/run_experiment.py --use-saved
```

## Repository layout

- `ude/types.py` - minimal protocols and dataclasses for dynamics, observation, and trajectories
- `ude/integrators.py` - fixed-step RK4 integrator + rollout helper
- `ude/systems.py` - system builders (damped oscillator with nonlinear drag), observation functions
- `ude/models.py` - UDE wrapper, residual MLP, black-box ODE baseline
- `ude/data.py` - synthetic trajectory generation and dataset
- `ude/train.py` - generic training loop
- `ude/eval.py` - evaluation helpers and metrics
- `ude/plots.py` - plotting utilities for the demo
- `ude/animations.py` - animation utilities for the demo
- `ude/registry.py` - lightweight registry for systems/models
- `scripts/run_experiment.py` - single entry point to run the full demo

## Notes

- Uses only PyTorch, Matplotlib, and TQDM; no external ODE solvers.
- Rollouts use a differentiable, batch-friendly RK4 integrator.
- All components share simple call signatures so systems and models can be swapped easily.

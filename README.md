# Hybrid-ML to Black Box: Sci-ML Modeling Comparison

Lightweight, end-to-end demo of gray-box modeling with a Universal Differential Equation (UDE). We generate noisy, synthetic data from a damped oscillator with missing nonlinear drag, then compare three models:

1. Mechanistic-only: known physics of the damped oscillator.
2. Black-box: neural ODE surrogate of the full dynamics.
3. UDE: partial known physics plus a learned residual term for the missing dynamics (drag).

The focus is on data efficiency and long-horizon stability rather than benchmark scores.

## Quickstart

Ensure you have `pixi` installed and then: 

```bash
pixi install
pixi run python scripts/run_experiment.py
```

Artifacts are written to `artifacts/`: time-series overlays, phase portrait, learned drag curve, and error curves.


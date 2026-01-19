"""
Lightweight Universal Differential Equation demo package.
"""

from .types import DynamicsFn, ObservationFn, TrajectoryBatch
from .integrators import rollout, rk4_step

__all__ = [
    "DynamicsFn",
    "ObservationFn",
    "TrajectoryBatch",
    "rollout",
    "rk4_step",
]


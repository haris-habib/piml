"""Experiment settings shared across simulation, fitting, and evaluation."""

from dataclasses import dataclass

import numpy as np

from .contracts import FloatArray
from .economic_model import EconomicParameters


@dataclass(frozen=True)
class ExperimentConfig:
    """Synthetic experiment settings, with separate training and held-out starts."""

    t_start: float
    t_end: float
    sample_step: float
    random_seed: int
    initial_states: tuple[FloatArray, ...]
    held_out_states: tuple[FloatArray, ...]
    feature_degree: int
    optimizer_threshold: float


def preliminary_parameters() -> EconomicParameters:
    """Return illustrative simulator coefficients and reference rates."""
    return EconomicParameters(
        alpha=0.4, beta=0.5, kappa=0.25, delta=0.2, gamma=0.8,
        phi_pi=1.5, phi_y=0.5, pi_star=2.0, r_star=1.0,
    )


def preliminary_config() -> ExperimentConfig:
    """Set up four training starts, then one validation and one test start."""
    return ExperimentConfig(
        t_start=0.0, t_end=20.0, sample_step=0.1, random_seed=23,
        initial_states=(
            np.array([2.0, -1.0, 0.5]),
            np.array([-1.5, 1.0, -0.5]),
            np.array([0.8, 1.5, 1.0]),
            np.array([-2.0, -0.6, 0.8]),
        ),
        held_out_states=(np.array([1.2, -0.7, 0.2]), np.array([-0.9, 0.5, -1.0])),
        feature_degree=1, optimizer_threshold=0.02,
    )

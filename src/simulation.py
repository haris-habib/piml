"""Reproducible synthetic trajectories and externally imposed controls."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.integrate import solve_ivp

from .contracts import FloatArray, Trajectory
from .economic_model import (
    EconomicParameters, NonlinearTerms, ShockParameters,
    rhs, rhs_controlled, rhs_nonlinear, validate_parameters,
)


@dataclass(frozen=True)
class ControlSchedule:
    """Known external controls: times (n,), values (n, 2) in [u_d, u_m] order.

    Values at solver evaluation times must be defined by a documented
    interpolation/hold rule. The policy-rate state q is never a control.
    """

    times: FloatArray
    values: FloatArray

    def at(self, t: float) -> FloatArray:
        """Look up external control values at a solver evaluation time.

        Args:
            t: Time in quarters within the schedule domain.
        Returns:
            [u_d(t), u_m(t)], shape (2,), under the declared hold or
            interpolation convention.
        """
        if not np.isfinite(t) or t < self.times[0] - 1e-10 or t > self.times[-1] + 1e-10:
            raise ValueError("Control lookup time is outside the schedule")
        index = np.searchsorted(self.times, t, side="right") - 1
        return self.values[max(0, min(index, len(self.times) - 1))].copy()


def make_control_schedule(
    times: FloatArray,
    kind: Literal["pulse", "piecewise", "smooth"],
    demand_amplitude: float,
    monetary_amplitude: float,
    seed: int,
) -> ControlSchedule:
    """Construct a deterministic, reproducible external shock schedule.

    Args:
        times: Increasing sample times in quarters, shape (n,).
        kind: Pulse, piecewise constant, or smooth control pattern.
        demand_amplitude: Scale of the demand disturbance.
        monetary_amplitude: Scale of the policy disturbance.
        seed: Local random seed, if a pattern requires randomness.
    Returns:
        Time-aligned two-column schedule, including the lookup rule.
    """
    grid = np.asarray(times, dtype=float)
    if grid.ndim != 1 or len(grid) < 3 or not np.all(np.isfinite(grid)) or not np.all(np.diff(grid) > 0):
        raise ValueError("times must be a strictly increasing grid of at least three samples")
    if not np.all(np.isfinite([demand_amplitude, monetary_amplitude])):
        raise ValueError("Control amplitudes must be finite")
    rng = np.random.default_rng(seed)
    fraction = (grid - grid[0]) / (grid[-1] - grid[0])
    values = np.zeros((len(grid), 2), dtype=float)
    if kind == "pulse":
        values[(fraction >= 0.20) & (fraction < 0.32), 0] = demand_amplitude
        values[(fraction >= 0.53) & (fraction < 0.65), 1] = monetary_amplitude
    elif kind == "piecewise":
        blocks = np.minimum((fraction * 8).astype(int), 7)
        levels = rng.choice([-1.0, 0.0, 1.0], size=(8, 2))
        values = levels[blocks] * np.array([demand_amplitude, monetary_amplitude])
    elif kind == "smooth":
        phases = rng.uniform(0, 2 * np.pi, size=2)
        values[:, 0] = demand_amplitude * np.sin(2 * np.pi * 2 * fraction + phases[0])
        values[:, 1] = monetary_amplitude * np.sin(2 * np.pi * 3 * fraction + phases[1])
    else:
        raise ValueError(f"Unknown schedule kind: {kind}")
    return ControlSchedule(grid, values)


def simulate(
    params: EconomicParameters,
    initial_state: FloatArray,
    times: FloatArray,
    controls: ControlSchedule | None = None,
    shock_params: ShockParameters | None = None,
    nonlinear_terms: NonlinearTerms | None = None,
) -> Trajectory:
    """Integrate one synthetic trajectory and check solver success.

    Args:
        params: Model parameters, with time measured in quarters.
        initial_state: Centered [y, p, q] at times[0], shape (3,).
        times: Strictly increasing output times, shape (n,).
        controls: Optional known external input schedule; required with
            shock_params and sampled into Trajectory.u.
        shock_params: Exogenous input multipliers, or None for no controls.
        nonlinear_terms: Optional separate ground-truth variant coefficients.
    Returns:
        Clean trajectory with x shape (n, 3), plus aligned u if controlled.
    Raises:
        ValueError: Inconsistent shapes or control arguments.
        RuntimeError: Integration fails or produces nonfinite states.
    """
    validate_parameters(params)
    grid = np.asarray(times, dtype=float)
    start = np.asarray(initial_state, dtype=float)
    if grid.ndim != 1 or len(grid) < 2 or not np.all(np.isfinite(grid)) or not np.all(np.diff(grid) > 0):
        raise ValueError("times must be a strictly increasing finite grid")
    if start.shape != (3,) or not np.all(np.isfinite(start)):
        raise ValueError("initial_state must be a finite [y, p, q] vector")
    if (controls is None) != (shock_params is None):
        raise ValueError("controls and shock_params must be supplied together")
    if controls is not None:
        if nonlinear_terms is not None:
            raise ValueError("Combined nonlinear/controlled variant is not defined")
        if controls.times.ndim != 1 or controls.values.shape != (len(controls.times), 2):
            raise ValueError("Control schedule must have shape (n, 2)")
        if not np.all(np.isfinite(controls.values)) or not np.all(np.diff(controls.times) > 0):
            raise ValueError("Control schedule must be finite with increasing times")
        if grid[0] < controls.times[0] - 1e-10 or grid[-1] > controls.times[-1] + 1e-10:
            raise ValueError("Control schedule does not cover simulation times")
        derivative = lambda t, x: rhs_controlled(t, x, params, controls.at(t), shock_params)
    elif nonlinear_terms is not None:
        derivative = lambda t, x: rhs_nonlinear(t, x, params, nonlinear_terms)
    else:
        derivative = lambda t, x: rhs(t, x, params)
    solution = solve_ivp(
        derivative, (float(grid[0]), float(grid[-1])), start, t_eval=grid,
        rtol=1e-9, atol=1e-11, max_step=float(np.min(np.diff(grid))),
    )
    if not solution.success or solution.y.shape != (3, len(grid)) or not np.all(np.isfinite(solution.y)):
        raise RuntimeError(f"Synthetic integration failed: {solution.message}")
    sampled_controls = None if controls is None else np.vstack([controls.at(t) for t in grid])
    return Trajectory(grid.copy(), solution.y.T.copy(), sampled_controls)


def simulate_many(
    params: EconomicParameters,
    initial_states: tuple[FloatArray, ...],
    times: FloatArray,
    controls: tuple[ControlSchedule, ...] | None = None,
    shock_params: ShockParameters | None = None,
) -> list[Trajectory]:
    """Simulate multiple starts and optional varied known controls.

    Args:
        params: Shared economic coefficients.
        initial_states: One initial [y, p, q] vector per trajectory.
        times: Common sample grid in quarters.
        controls: One schedule per start, or None for unforced trajectories.
        shock_params: Control multipliers when controls are present.
    Returns:
        Trajectories in the same order as initial_states.
    """
    if not initial_states:
        raise ValueError("At least one initial state is required")
    if controls is not None and len(controls) != len(initial_states):
        raise ValueError("One control schedule is required per initial state")
    return [
        simulate(params, state, times, None if controls is None else controls[i], shock_params)
        for i, state in enumerate(initial_states)
    ]

"""Autonomous held-out forecasts and simple comparison models."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .contracts import FloatArray, ForecastResult, IdentificationResult, Trajectory
from .simulation import ControlSchedule


@dataclass(frozen=True)
class LinearBenchmark:
    """Continuous-time matrix dx/dt = A x fitted on training trajectories."""

    matrix: FloatArray


def forecast_identified(
    identified: IdentificationResult,
    initial_state: FloatArray,
    times: FloatArray,
    future_controls: ControlSchedule | None = None,
) -> ForecastResult:
    """Roll out fitted dynamics without resetting from observed future states.

    Args:
        identified: Fitted sparse dynamics.
        initial_state: Held-out [y, p, q] at forecast origin, shape (3,).
        times: Forecast grid in quarters, shape (n,).
        future_controls: Required for a controlled fit; results are conditional
            on this known/scenario schedule, not unconditional predictions.
    Returns:
        Autonomous or scenario-conditional predicted states, shape (n, 3).
    Raises:
        RuntimeError: Integration is unstable or unsuccessful.
    """
    grid = np.asarray(times, dtype=float)
    start = np.asarray(initial_state, dtype=float)
    if grid.ndim != 1 or len(grid) < 2 or not np.all(np.diff(grid) > 0) or start.shape != (3,):
        raise ValueError("Forecast needs increasing times and a three-state origin")
    controlled = bool(getattr(identified.model, "_project_uses_controls", False))
    if controlled != (future_controls is not None):
        raise ValueError("Controlled models require a future control scenario")
    try:
        if controlled:
            predicted = identified.model.simulate(start, grid, u=future_controls.at)
        else:
            predicted = identified.model.simulate(start, grid)
    except Exception as exc:
        raise RuntimeError(f"Identified-model rollout failed: {exc}") from exc
    predicted = np.asarray(predicted, dtype=float)
    if predicted.shape != (len(grid), 3) or not np.all(np.isfinite(predicted)):
        raise RuntimeError("Identified-model rollout was incomplete or nonfinite")
    return ForecastResult(grid.copy(), predicted)


def persistence_forecast(
    initial_state: FloatArray, times: FloatArray
) -> ForecastResult:
    """Use the last state at the forecast origin as a simple benchmark.

    Args:
        initial_state: Held-out starting state, shape (3,).
        times: Forecast times, shape (n,).
    Returns:
        Repeated state predictions, shape (n, 3).
    """
    grid = np.asarray(times, dtype=float)
    start = np.asarray(initial_state, dtype=float)
    if grid.ndim != 1 or len(grid) < 1 or start.shape != (3,):
        raise ValueError("Persistence needs time samples and a three-state origin")
    return ForecastResult(grid.copy(), np.repeat(start[None, :], len(grid), axis=0))


def fit_linear_benchmark(train: list[Trajectory]) -> object:
    """Fit a declared linear dynamical benchmark on training data only.

    Args:
        train: Training trajectories with sample times and states; any
            control handling must match the identified model comparison.
    Returns:
        Fitted linear benchmark object for held-out forecasts.
    """
    if not train or any(path.u is not None for path in train):
        raise ValueError("Linear benchmark requires unforced training trajectories")
    states = []
    derivatives = []
    for path in train:
        if len(path.t) < 3:
            raise ValueError("Each trajectory needs at least three samples")
        states.append(path.x)
        derivatives.append(np.gradient(path.x, path.t, axis=0, edge_order=2))
    x = np.vstack(states)
    x_dot = np.vstack(derivatives)
    matrix = np.linalg.lstsq(x, x_dot, rcond=None)[0].T
    return LinearBenchmark(matrix)


def forecast_linear_benchmark(
    benchmark: object, initial_state: FloatArray, times: FloatArray
) -> ForecastResult:
    """Roll out the fitted linear benchmark from a held-out origin.

    Args:
        benchmark: Training-only fitted linear model.
        initial_state: Held-out [y, p, q], shape (3,).
        times: Forecast grid in quarters, shape (n,).
    Returns:
        Predicted states, shape (n, 3), with no repeated reinitialization.
    """
    if not isinstance(benchmark, LinearBenchmark):
        raise TypeError("benchmark must be a fitted LinearBenchmark")
    grid = np.asarray(times, dtype=float)
    start = np.asarray(initial_state, dtype=float)
    solution = solve_ivp(lambda t, x: benchmark.matrix @ x,
                         (float(grid[0]), float(grid[-1])), start, t_eval=grid,
                         rtol=1e-9, atol=1e-11)
    if not solution.success or solution.y.shape != (3, len(grid)) or not np.all(np.isfinite(solution.y)):
        raise RuntimeError(f"Linear benchmark rollout failed: {solution.message}")
    return ForecastResult(grid.copy(), solution.y.T.copy())

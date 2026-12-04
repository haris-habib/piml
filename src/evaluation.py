"""Split and compare trajectories without leaking held-out futures."""

import numpy as np

from .contracts import FloatArray, ForecastResult, Trajectory


def split_trajectories(
    trajectories: list[Trajectory],
    train_count: int,
    validation_count: int,
) -> tuple[list[Trajectory], list[Trajectory], list[Trajectory]]:
    """Partition complete trajectories in order and reject repeated objects.

    Args:
        trajectories: Ordered synthetic trajectories with starts and shocks
            assigned by the caller.
        train_count: Number of fitting trajectories.
        validation_count: Number of tuning trajectories.
    Returns:
        (train, validation, test) lists; test receives the remainder.
    """
    if train_count < 1 or validation_count < 1 or train_count + validation_count >= len(trajectories):
        raise ValueError("Splits must leave at least one trajectory in each set")
    if len({id(path) for path in trajectories}) != len(trajectories):
        raise ValueError("The same trajectory object cannot appear twice")
    return (trajectories[:train_count],
            trajectories[train_count:train_count + validation_count],
            trajectories[train_count + validation_count:])


def state_errors(actual: FloatArray, predicted: FloatArray) -> dict[str, float]:
    """Compute per-state RMSE and MAE plus aggregate trajectory error.

    Args:
        actual: Held-out [y, p, q] states, shape (n, 3).
        predicted: Forecast [y, p, q] states at the same times and units.
    Returns:
        Named metrics for each state and the full trajectory; nonfinite or
        shape-mismatched forecasts are reported as failures.
    """
    truth = np.asarray(actual, dtype=float)
    estimate = np.asarray(predicted, dtype=float)
    if truth.shape != estimate.shape or truth.ndim != 2 or truth.shape[1] != 3:
        raise ValueError("Forecast and truth must have matching (n, 3) shapes")
    if not np.all(np.isfinite(truth)) or not np.all(np.isfinite(estimate)):
        raise ValueError("Forecast and truth must be finite")
    error = estimate - truth
    result = {}
    for j, name in enumerate(("y", "p", "q")):
        result[f"rmse_{name}"] = float(np.sqrt(np.mean(error[:, j] ** 2)))
        result[f"mae_{name}"] = float(np.mean(np.abs(error[:, j])))
    result["trajectory_rmse"] = float(np.sqrt(np.mean(error ** 2)))
    return result


def evaluate_forecasts(
    actual: Trajectory,
    forecasts: dict[str, ForecastResult],
    horizons: tuple[int, ...],
) -> list[dict[str, float | str | int]]:
    """Compare models on short and long held-out rollout horizons.

    Args:
        actual: Entire held-out truth, including the forecast origin.
        forecasts: Named model predictions aligned to actual.t.
        horizons: Positive sample-step offsets. Each comparison includes the
            origin and every sample through that offset.
    Returns:
        Rows identifying model, horizon, metrics, and any failed rollout.
    """
    rows = []
    for name, forecast in forecasts.items():
        for horizon in horizons:
            row: dict[str, float | str | int] = {"model": name, "horizon_steps": horizon}
            if horizon < 1 or horizon >= len(actual.t):
                row["status"] = "invalid horizon"
            else:
                try:
                    if len(forecast.t) <= horizon or not np.allclose(
                        forecast.t[:horizon + 1], actual.t[:horizon + 1]
                    ):
                        raise ValueError("Forecast times are not aligned")
                    row.update(state_errors(actual.x[:horizon + 1], forecast.predicted_x[:horizon + 1]))
                    row["status"] = "ok"
                except ValueError as exc:
                    row["status"] = str(exc)
            rows.append(row)
    return rows

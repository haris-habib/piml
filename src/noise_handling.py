"""Separate observation error from economic shocks and compare estimators."""

import numpy as np
from scipy.signal import savgol_filter

from .contracts import FloatArray, Observations, Trajectory
from .economic_model import EconomicParameters
from .evaluation import state_errors
from .forecasting import forecast_identified
from .sindy_models import build_sindy_model, coefficient_recovery, fit_sindy, theoretical_coefficients


def add_measurement_noise(
    clean: Trajectory, noise_std: FloatArray, seed: int
) -> Observations:
    """Add reproducible observation error without altering the dynamics.

    Args:
        clean: Synthetic ground-truth trajectory.
        noise_std: Per-state standard deviations, shape (3,), in percentage
            points; separate from demand and policy disturbances.
        seed: Local random seed.
    Returns:
        Noisy measured array paired with the unchanged clean trajectory.
    """
    scale = np.asarray(noise_std, dtype=float)
    if scale.shape != (3,) or not np.all(np.isfinite(scale)) or np.any(scale < 0):
        raise ValueError("noise_std must be three finite nonnegative scales")
    rng = np.random.default_rng(seed)
    return Observations(clean, clean.x + rng.normal(0.0, scale, size=clean.x.shape))


def smooth_and_differentiate(
    times: FloatArray,
    observed_x: FloatArray,
    window_length: int,
    polynomial_order: int,
) -> tuple[FloatArray, FloatArray]:
    """Estimate smoothed states and derivatives with Savitzky–Golay filtering.

    Args:
        times: Uniform, increasing quarter grid, shape (n,).
        observed_x: Noisy [y, p, q] observations, shape (n, 3).
        window_length: Odd number of samples in each local filter window.
        polynomial_order: Local polynomial degree below window_length.
    Returns:
        (smoothed states, derivatives), each shape (n, 3), with derivatives
        in percentage points per quarter.
    """
    grid = np.asarray(times, dtype=float)
    x = np.asarray(observed_x, dtype=float)
    if x.shape != (len(grid), 3) or not np.all(np.isfinite(x)):
        raise ValueError("observed_x must be finite with shape (n, 3)")
    if len(grid) < 3 or not np.allclose(np.diff(grid), grid[1] - grid[0]):
        raise ValueError("Savitzky–Golay requires uniform sample spacing")
    if window_length % 2 != 1 or window_length > len(grid) or polynomial_order >= window_length:
        raise ValueError("Choose an odd window no longer than the series and a lower polynomial order")
    smoothed = savgol_filter(x, window_length, polynomial_order, axis=0, mode="interp")
    derivatives = savgol_filter(x, window_length, polynomial_order, deriv=1,
                                delta=float(grid[1] - grid[0]), axis=0, mode="interp")
    return smoothed, derivatives


def noise_sensitivity_experiment(
    train: list[Trajectory],
    validation: list[Trajectory],
    test: list[Trajectory],
    noise_levels: FloatArray,
    seeds: tuple[int, ...],
    params: EconomicParameters,
) -> list[dict[str, float | str]]:
    """Compare STLSQ, smoothing+STLSQ, and SR3 across noise levels.

    Args:
        train: Fitting trajectories.
        validation: Hyperparameter-selection trajectories.
        test: Final untouched evaluation trajectories.
        noise_levels: Observation-error scales in percentage points.
        seeds: Replicate seeds for noise generation.
        params: Known synthetic coefficients for recovery scoring.
    Returns:
        One metrics record per method, noise level, and seed; records include
        coefficient, term-selection, and trajectory errors when evaluable.
    """
    if not train or not validation or not test:
        raise ValueError("Noise experiment needs separate train, validation, and test paths")
    rows: list[dict[str, float | str]] = []
    for level in np.asarray(noise_levels, dtype=float):
        if level < 0 or not np.isfinite(level):
            raise ValueError("Noise levels must be finite and nonnegative")
        for seed in seeds:
            observed = [add_measurement_noise(path, np.full(3, level), seed + j)
                        for j, path in enumerate(train)]
            for method in ("raw_stlsq", "smoothed_stlsq", "raw_sr3"):
                try:
                    if method == "smoothed_stlsq":
                        filtered = [smooth_and_differentiate(item.source.t,
                                                              item.observed_x, 11, 3)
                                    for item in observed]
                        fitting_data: list[Trajectory | Observations] = [
                            Observations(item.source, smoothed)
                            for item, (smoothed, _) in zip(observed, filtered)
                        ]
                        estimated_derivatives = [derivative for _, derivative in filtered]
                    else:
                        fitting_data = observed
                        estimated_derivatives = None
                    optimizer = "sr3" if method == "raw_sr3" else "stlsq"
                    candidates = []
                    for threshold in (0.01, 0.03, 0.07):
                        fitted = fit_sindy(build_sindy_model(1, optimizer, threshold),
                                           fitting_data, estimated_derivatives)
                        validation_scores = []
                        for path in validation:
                            predicted = forecast_identified(fitted, path.x[0], path.t)
                            validation_scores.append(state_errors(path.x, predicted.predicted_x)["trajectory_rmse"])
                        candidates.append((float(np.mean(validation_scores)), threshold, fitted))
                    _, chosen_threshold, fitted = min(candidates, key=lambda row: row[0])
                    test_scores = [state_errors(path.x,
                                   forecast_identified(fitted, path.x[0], path.t).predicted_x)["trajectory_rmse"]
                                   for path in test]
                    truth = theoretical_coefficients(fitted.feature_names, params)
                    recovery = coefficient_recovery(fitted, truth, fitted.feature_names)
                    rows.append({"noise_std": float(level), "seed": float(seed), "method": method,
                                 "threshold": chosen_threshold,
                                 "test_trajectory_rmse": float(np.mean(test_scores)),
                                 "status": "ok", **recovery})
                except (ValueError, RuntimeError, TypeError) as exc:
                    rows.append({"noise_std": float(level), "seed": float(seed), "method": method,
                                 "status": f"failed: {exc}"})
    return rows

"""Simulate the linear macro model under alternative Taylor rule coefficients."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import expm, solve_discrete_lyapunov

from .contracts import FloatArray
from .economic_model import EconomicParameters, ShockParameters, jacobian
from .simulation import ControlSchedule


@dataclass(frozen=True)
class PolicyVariance:
    """Policy responses, state variances in squared percentage points, and stability."""

    phi_pi: float
    phi_y: float
    var_y: float
    var_p: float
    stable: bool
    max_real_eigenvalue: float = float("nan")
    var_q: float = float("nan")


def _shock_parameters(persistence: FloatArray, stationary_sd: FloatArray) -> tuple[FloatArray, FloatArray]:
    rho = np.asarray(persistence, dtype=float)
    sd = np.asarray(stationary_sd, dtype=float)
    if (rho.shape != (2,) or sd.shape != (2,)
            or not np.isfinite(rho).all() or not np.isfinite(sd).all()
            or np.any(np.abs(rho) >= 1) or np.any(sd < 0)):
        raise ValueError("Provide two stationary AR(1) coefficients and nonnegative shock scales")
    return rho, sd


def make_persistent_shocks(
    quarters: int, persistence: FloatArray, stationary_sd: FloatArray, seed: int,
) -> ControlSchedule:
    """Draw independent quarterly AR(1) demand and monetary disturbances."""
    if quarters < 2:
        raise ValueError("Provide at least two quarters")
    rho, sd = _shock_parameters(persistence, stationary_sd)
    rng = np.random.default_rng(seed)
    values = np.empty((quarters + 1, 2))
    values[0] = rng.normal(size=2) * sd
    innovations = rng.normal(size=(quarters, 2)) * sd * np.sqrt(1.0 - rho**2)
    for k in range(quarters):
        values[k + 1] = rho * values[k] + innovations[k]
    return ControlSchedule(np.arange(quarters + 1, dtype=float), values)


def _held_transition(
    matrix: FloatArray, shock_params: ShockParameters, step: float,
) -> tuple[FloatArray, FloatArray]:
    # exp(h * [A B; 0 0]) gives the exact state and held-input maps, even
    # for a singular A. The controls enter the y and q derivative equations.
    generator = np.zeros((5, 5))
    generator[:3, :3] = matrix
    generator[0, 3] = shock_params.b_d
    generator[2, 4] = shock_params.b_m
    transition = expm(step * generator)
    return transition[:3, :3], transition[:3, 3:]


def evaluate_policy_grid(
    baseline: EconomicParameters,
    policy_pairs: FloatArray,
    shock_params: ShockParameters,
    common_shocks: ControlSchedule,
    initial_state: FloatArray,
    burn_in_samples: int,
) -> list[PolicyVariance]:
    """Compare policy coefficients under identical persistent disturbances.

    Args:
        baseline: Fixed economic coefficients except policy responses.
        policy_pairs: Candidate [phi_pi, phi_y] rows, shape (m, 2).
        shock_params: Shared disturbance multipliers.
        common_shocks: Same long seeded shock path for every policy, on an
            evenly spaced grid. Each input holds until the next sample.
        initial_state: Common centered start, shape (3,).
        burn_in_samples: Initial samples excluded from variance estimation.
    Returns:
        Variance and stability record for every policy pair. Unstable runs
        are flagged rather than silently discarded. Variances use all retained
        state samples with population normalization (division by sample count).
    """
    pairs = np.asarray(policy_pairs, dtype=float)
    start = np.asarray(initial_state, dtype=float)
    times = np.asarray(common_shocks.times, dtype=float)
    values = np.asarray(common_shocks.values, dtype=float)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs):
        raise ValueError("Policy grid must have shape (m, 2) with at least one pair")
    if start.shape != (3,) or not np.isfinite(start).all():
        raise ValueError("Initial state must be a finite [y, p, q] vector")
    if times.ndim != 1 or not np.isfinite(times).all() or values.shape != (len(times), 2) or not np.isfinite(values).all():
        raise ValueError("Shock samples must be finite [u_d, u_m] values on a 1-D time grid")
    intervals = np.diff(times)
    if not len(intervals) or not np.all(intervals > 0) or not np.allclose(intervals, intervals[0]):
        raise ValueError("Shock times must be evenly spaced and increasing")
    if not isinstance(burn_in_samples, (int, np.integer)) or not 0 <= burn_in_samples <= len(times) - 2:
        raise ValueError("Burn-in must leave at least two state samples")
    if not np.isfinite([shock_params.b_d, shock_params.b_m]).all():
        raise ValueError("Shock multipliers must be finite")

    results: list[PolicyVariance] = []
    stable_indices = []
    transitions = []
    input_maps = []
    for index, (phi_pi, phi_y) in enumerate(pairs):
        policy = replace(baseline, phi_pi=float(phi_pi), phi_y=float(phi_y))
        matrix = jacobian(policy)
        max_real = float(np.max(np.linalg.eigvals(matrix).real))
        stable = max_real < -1e-10
        results.append(PolicyVariance(float(phi_pi), float(phi_y), np.nan, np.nan, stable, max_real))
        if stable:
            transition, input_map = _held_transition(matrix, shock_params, float(intervals[0]))
            stable_indices.append(index)
            transitions.append(transition)
            input_maps.append(input_map)

    if not stable_indices:
        return results
    transition_matrices = np.stack(transitions)
    input_matrices = np.stack(input_maps)
    states = np.broadcast_to(start, (len(stable_indices), 3)).copy()
    means = np.zeros_like(states)
    squared_deviations = np.zeros_like(states)
    count = 0
    for k in range(len(times)):
        if k >= burn_in_samples:
            count += 1
            difference = states - means
            means += difference / count
            squared_deviations += difference * (states - means)
        if k < len(times) - 1:
            states = (transition_matrices @ states[..., None])[..., 0] + input_matrices @ values[k]

    for index, (var_y, var_p, var_q) in zip(stable_indices, squared_deviations / count):
        results[index] = replace(results[index], var_y=float(var_y), var_p=float(var_p), var_q=float(var_q))
    return results


def pareto_efficient_mask(results: list[PolicyVariance]) -> list[bool]:
    """Keep policies with no alternative weakly better on both and strictly better on one.

    Args:
        results: Policy variance records, including possible unstable cases.
    Returns:
        Boolean mask in input order; only stable, finite records qualify.
    """
    efficient = [False] * len(results)
    indices = [i for i, row in enumerate(results) if row.stable and np.isfinite([row.var_y, row.var_p]).all()]
    variances = np.array([(results[i].var_y, results[i].var_p) for i in indices])
    for index, point in zip(indices, variances):
        dominated = np.any(np.all(variances <= point, axis=1) & np.any(variances < point, axis=1))
        efficient[index] = not bool(dominated)
    return efficient


def stationary_policy_variances(
    policy: EconomicParameters, shock_params: ShockParameters,
    persistence: FloatArray, stationary_sd: FloatArray,
) -> FloatArray:
    """Return population variances for the quarterly AR(1) shock specification."""
    rho, sd = _shock_parameters(persistence, stationary_sd)
    if not np.isfinite([shock_params.b_d, shock_params.b_m]).all():
        raise ValueError("Shock multipliers must be finite")
    matrix = jacobian(policy)
    if np.max(np.linalg.eigvals(matrix).real) >= -1e-10:
        return np.full(3, np.nan)
    transition, input_map = _held_transition(matrix, shock_params, 1.0)
    augmented = np.zeros((5, 5))
    augmented[:3, :3] = transition
    augmented[:3, 3:] = input_map
    augmented[3:, 3:] = np.diag(rho)
    innovations = np.diag(np.r_[np.zeros(3), sd**2 * (1.0 - rho**2)])
    covariance = solve_discrete_lyapunov(augmented, innovations)
    return covariance.diagonal()[:3].copy()

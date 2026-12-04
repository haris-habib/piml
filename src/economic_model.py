"""Continuous-time IS–Phillips–Taylor system.

One time unit is one quarter. States and rates use percentage points; model
parameters are illustrative coefficients, not empirical estimates.
"""

from dataclasses import dataclass

import numpy as np

from .contracts import FloatArray


@dataclass(frozen=True)
class EconomicParameters:
    """Baseline coefficients and reference rates, per quarter/percentage point.

    alpha: output-gap reversion; beta: real-rate response; kappa: Phillips
    coupling; delta: inflation adjustment; gamma: policy adjustment speed;
    phi_pi and phi_y: policy responses. pi_star and r_star define the
    original-variable reference point. Values are illustrative, not estimates.
    """

    alpha: float
    beta: float
    kappa: float
    delta: float
    gamma: float
    phi_pi: float
    phi_y: float
    pi_star: float
    r_star: float


@dataclass(frozen=True)
class ShockParameters:
    """Strengths of externally observed demand and policy disturbances."""

    b_d: float
    b_m: float


@dataclass(frozen=True)
class NonlinearTerms:
    """Optional coefficients for a separate nonlinear synthetic experiment."""

    c_yp: float
    c_y2: float


def validate_parameters(params: EconomicParameters) -> None:
    """Validate finite values and economically declared sign/range assumptions.

    Args:
        params: All nine baseline coefficients/reference values.
    Returns:
        None; raises ValueError for invalid parameters.
    """
    values = np.asarray(tuple(vars(params).values()), dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("All economic parameters must be finite")
    for name in ("alpha", "beta", "kappa", "delta", "gamma", "phi_pi"):
        if getattr(params, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if params.phi_y < 0:
        raise ValueError("phi_y must be nonnegative")


def _state(x: FloatArray) -> FloatArray:
    state = np.asarray(x, dtype=float)
    if state.shape != (3,) or not np.all(np.isfinite(state)):
        raise ValueError("State must be a finite [y, p, q] vector of shape (3,)")
    return state


def rhs(t: float, x: FloatArray, params: EconomicParameters) -> FloatArray:
    """Evaluate the centered, uncontrolled [dy/dt, dp/dt, dq/dt] equations.

    Args:
        t: Time in quarters; included for solve_ivp compatibility.
        x: State [y, p, q], shape (3,), in percentage points.
        params: Baseline economic coefficients and reference rates.
    Returns:
        Derivative vector, shape (3,), in percentage points per quarter.
    """
    validate_parameters(params)
    y, p, q = _state(x)
    return np.array(
        [-params.alpha * y - params.beta * (q - p),
         params.kappa * y - params.delta * p,
         params.gamma * (params.phi_y * y + params.phi_pi * p - q)],
        dtype=float,
    )


def rhs_original(
    t: float, x_original: FloatArray, params: EconomicParameters
) -> FloatArray:
    """Evaluate equivalent equations using original states [y, pi, i].

    Args:
        t: Time in quarters.
        x_original: Output gap, inflation, nominal rate; shape (3,).
        params: Coefficients, inflation target, and reference real rate.
    Returns:
        [dy/dt, dpi/dt, di/dt], shape (3,), per quarter.
    """
    validate_parameters(params)
    y, pi, rate = _state(x_original)
    return np.array(
        [-params.alpha * y - params.beta * (rate - pi - params.r_star),
         params.kappa * y - params.delta * (pi - params.pi_star),
         params.gamma * (params.r_star + params.pi_star
                         + params.phi_pi * (pi - params.pi_star)
                         + params.phi_y * y - rate)],
        dtype=float,
    )


def rhs_controlled(
    t: float,
    x: FloatArray,
    params: EconomicParameters,
    u: FloatArray,
    shock_params: ShockParameters,
) -> FloatArray:
    """Add observed external shocks to the centered baseline equations.

    Args:
        t: Time in quarters.
        x: Endogenous state [y, p, q], shape (3,).
        params: Baseline coefficients.
        u: Exogenous [demand shock, monetary shock], shape (2,).
        shock_params: Demand and policy shock multipliers.
    Returns:
        Controlled state derivatives, shape (3,), per quarter.
    """
    control = np.asarray(u, dtype=float)
    if control.shape != (2,) or not np.all(np.isfinite(control)):
        raise ValueError("Control must be finite [u_d, u_m] of shape (2,)")
    strengths = np.asarray([shock_params.b_d, shock_params.b_m])
    if not np.all(np.isfinite(strengths)):
        raise ValueError("Shock multipliers must be finite")
    derivative = rhs(t, x, params)
    derivative[[0, 2]] += strengths * control
    return derivative


def rhs_nonlinear(
    t: float, x: FloatArray, params: EconomicParameters, terms: NonlinearTerms
) -> FloatArray:
    """Evaluate a documented nonlinear synthetic variant of the baseline.

    Args:
        t: Time in quarters.
        x: Centered state [y, p, q], shape (3,).
        params: Unchanged baseline coefficients.
        terms: Coefficients of explicitly chosen small nonlinear terms.
    Returns:
        Variant state derivatives, shape (3,), per quarter.
    """
    if not np.all(np.isfinite([terms.c_yp, terms.c_y2])):
        raise ValueError("Nonlinear coefficients must be finite")
    y, p, _ = _state(x)
    derivative = rhs(t, x, params)
    derivative[0] += terms.c_yp * y * p + terms.c_y2 * y * y
    return derivative


def equilibrium(params: EconomicParameters) -> FloatArray:
    """Return the centered zero-shock equilibrium [y, p, q].

    Args:
        params: Baseline coefficients and reference values.
    Returns:
        Equilibrium state, shape (3,), in percentage points.
    """
    validate_parameters(params)
    return np.zeros(3, dtype=float)


def jacobian(params: EconomicParameters) -> FloatArray:
    """Return the baseline linear Jacobian for stability analysis.

    Args:
        params: Baseline coefficients.
    Returns:
        Matrix with shape (3, 3), in inverse quarters. Its eigenvalues
        determine local stability of the centered baseline.
    """
    validate_parameters(params)
    return np.array(
        [[-params.alpha, params.beta, -params.beta],
         [params.kappa, -params.delta, 0.0],
         [params.gamma * params.phi_y, params.gamma * params.phi_pi,
          -params.gamma]],
        dtype=float,
    )

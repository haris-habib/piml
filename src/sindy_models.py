"""Sparse identification with PySINDy, using explicit trajectory splits."""

from typing import Literal

import numpy as np
import pysindy as ps

from .contracts import FloatArray, IdentificationResult, Observations, Trajectory
from .economic_model import EconomicParameters, NonlinearTerms, ShockParameters


def build_sindy_model(
    feature_degree: int,
    optimizer: Literal["stlsq", "sr3"],
    threshold: float,
    use_controls: bool = False,
    discrete_time: bool = False,
    *,
    include_bias: bool = False,
    normalize_columns: bool = False,
    ridge_alpha: float = 1e-8,
) -> object:
    """Configure a PySINDy model with a declared library and optimizer.

    Args:
        feature_degree: Maximum polynomial degree from 1 through 5. Control
            features are appended only if use_controls.
        optimizer: STLSQ or SR3 sparse regression.
        threshold: Sparsity cutoff, fixed or selected by the caller.
        use_controls: Whether to expect exogenous [u_d, u_m] samples.
        discrete_time: Use a quarterly state-to-next-state map for sparse
            empirical samples instead of continuous-time derivatives.
        include_bias: Allow a constant term, for example in empirical data.
        normalize_columns: Normalize polynomial columns during sparse fitting.
        ridge_alpha: Ridge penalty used during STLSQ support selection.
    Returns:
        An unfitted PySINDy model object.
    """
    if feature_degree not in range(1, 6) or threshold < 0 or not np.isfinite(threshold):
        raise ValueError("Choose a degree from 1 through 5 and a finite nonnegative threshold")
    if ridge_alpha < 0 or not np.isfinite(ridge_alpha):
        raise ValueError("Ridge alpha must be finite and nonnegative")
    if optimizer == "stlsq":
        sparse_optimizer = ps.STLSQ(threshold=threshold, alpha=ridge_alpha,
                                    normalize_columns=normalize_columns)
    elif optimizer == "sr3":
        # The L0 proximal cutoff is sqrt(2 * lambda) at relaxation parameter 1.
        sparse_optimizer = ps.SR3(reg_weight_lam=threshold**2 / 2,
                                   regularizer="L0", relax_coeff_nu=1.0,
                                   normalize_columns=normalize_columns)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer}")
    library = ps.PolynomialLibrary(degree=feature_degree, include_bias=include_bias)
    if discrete_time:
        if not hasattr(ps, "DiscreteSINDy"):
            raise RuntimeError("Installed PySINDy lacks DiscreteSINDy; use a compatible version")
        model = ps.DiscreteSINDy(feature_library=library, optimizer=sparse_optimizer)
    else:
        model = ps.SINDy(feature_library=library, optimizer=sparse_optimizer)
    model._project_uses_controls = use_controls
    model._project_discrete_time = discrete_time
    return model


def fit_sindy(
    model: object,
    trajectories: list[Trajectory | Observations],
    precomputed_derivatives: list[FloatArray] | None = None,
) -> IdentificationResult:
    """Fit sparse state equations using training trajectories only.

    Args:
        model: Configured, unfitted PySINDy instance.
        trajectories: Clean or measured training trajectories with aligned
            times and optional u arrays. Never include held-out trajectories.
            For Observations, fit observed_x while preserving source.x.
        precomputed_derivatives: Optional arrays of known synthetic RHS or
            estimated derivatives, each shape (n, 3). Reject this argument
            for discrete-time fits. If absent, PySINDy estimates derivatives.
    Returns:
        Fitted model, feature names, coefficients, and three equations.
    """
    if not trajectories:
        raise ValueError("At least one training trajectory is required")
    samples = [np.asarray(item.observed_x if isinstance(item, Observations) else item.x, dtype=float)
               for item in trajectories]
    sources = [item.source if isinstance(item, Observations) else item for item in trajectories]
    for x, source in zip(samples, sources):
        if x.ndim != 2 or x.shape != (len(source.t), 3) or not np.all(np.isfinite(x)):
            raise ValueError("Each training state array must be finite with shape (n, 3)")
    uses_controls = bool(getattr(model, "_project_uses_controls", False))
    if uses_controls and any(source.u is None or source.u.shape != (len(source.t), 2) for source in sources):
        raise ValueError("Controlled fitting needs aligned (n, 2) inputs for every trajectory")
    if not uses_controls and any(source.u is not None for source in sources):
        raise ValueError("Build a controlled model when passing control trajectories")
    if precomputed_derivatives is not None:
        if getattr(model, "_project_discrete_time", False):
            raise ValueError("Precomputed derivatives are incompatible with discrete-time fitting")
        if len(precomputed_derivatives) != len(samples) or any(
            np.asarray(dx).shape != x.shape for dx, x in zip(precomputed_derivatives, samples)
        ):
            raise ValueError("Precomputed derivatives must align with training states")
    kwargs: dict[str, object] = {"t": [source.t for source in sources]}
    if uses_controls:
        kwargs["u"] = [source.u for source in sources]
    if precomputed_derivatives is not None:
        kwargs["x_dot"] = precomputed_derivatives
    model.fit(samples, **kwargs)
    names = tuple(model.get_feature_names())
    coefficients = np.asarray(model.coefficients(), dtype=float)
    if coefficients.shape != (3, len(names)):
        raise RuntimeError("Fitted coefficient matrix has an unexpected shape")
    return IdentificationResult(model, names, coefficients, extract_equations(model))


def extract_equations(model: object) -> tuple[str, str, str]:
    """Format identified equations in [y, p, q] output order.

    Args:
        model: Fitted PySINDy model.
    Returns:
        Three equations with selected terms and coefficients, labeled as
        derivatives or next-quarter states according to model mode.
    """
    names = model.equations(precision=4)
    if len(names) != 3:
        raise RuntimeError("Expected exactly three identified equations")
    rename = {"x0": "y", "x1": "p", "x2": "q", "u0": "u_d", "u1": "u_m"}
    import re
    return tuple(re.sub(r"\b(?:x[012]|u[01])\b", lambda m: rename[m.group()], eq) for eq in names)


def coefficient_recovery(
    identified: IdentificationResult,
    true_coefficients: FloatArray,
    true_feature_names: tuple[str, ...],
) -> dict[str, float]:
    """Score term selection and coefficient error against known synthetic truth.

    Args:
        identified: Fitted sparse equations.
        true_coefficients: Ground-truth matrix, shape (3, number of features).
        true_feature_names: Names matching columns of true_coefficients.
    Returns:
        Relative coefficient error and active-term precision/recall, using
        an explicit convention for zero coefficients and unmatched features.
    """
    truth = np.asarray(true_coefficients, dtype=float)
    if truth.shape != (3, len(true_feature_names)):
        raise ValueError("Ground-truth coefficient shape does not match feature names")
    true_map = {name: truth[:, index] for index, name in enumerate(true_feature_names)}
    fit_map = {name: identified.coefficients[:, index] for index, name in enumerate(identified.feature_names)}
    all_names = set(true_map) | set(fit_map)
    true_vector = np.concatenate([true_map.get(name, np.zeros(3)) for name in sorted(all_names)])
    fit_vector = np.concatenate([fit_map.get(name, np.zeros(3)) for name in sorted(all_names)])
    selected_true = np.abs(true_vector) > 1e-10
    selected_fit = np.abs(fit_vector) > 1e-10
    tp = int(np.count_nonzero(selected_true & selected_fit))
    precision = tp / max(1, int(np.count_nonzero(selected_fit)))
    recall = tp / max(1, int(np.count_nonzero(selected_true)))
    denominator = np.linalg.norm(true_vector)
    relative_error = np.linalg.norm(fit_vector - true_vector) / denominator if denominator else float("nan")
    return {"relative_coefficient_error": float(relative_error),
            "active_term_precision": precision, "active_term_recall": recall,
            "active_terms": float(np.count_nonzero(selected_fit))}


def theoretical_coefficients(
    feature_names: tuple[str, ...], params: EconomicParameters,
    shocks: ShockParameters | None = None,
    nonlinear_terms: NonlinearTerms | None = None,
) -> FloatArray:
    """Return exact synthetic coefficients in a fitted library's feature order.

    Args:
        feature_names: Names returned by the fitted PySINDy library.
        params: Known baseline economic coefficients.
        shocks: Known control multipliers, when controls are included.
        nonlinear_terms: Known coefficients of the separate nonlinear variant.
    Returns:
        Three-row coefficient matrix aligned with feature_names.
    """
    matrix = np.zeros((3, len(feature_names)), dtype=float)
    columns = {name: index for index, name in enumerate(feature_names)}
    base = {
        "x0": (-params.alpha, params.kappa, params.gamma * params.phi_y),
        "x1": (params.beta, -params.delta, params.gamma * params.phi_pi),
        "x2": (-params.beta, 0.0, -params.gamma),
    }
    if shocks is not None:
        base["u0"] = (shocks.b_d, 0.0, 0.0)
        base["u1"] = (0.0, 0.0, shocks.b_m)
    if nonlinear_terms is not None:
        base["x0 x1"] = (nonlinear_terms.c_yp, 0.0, 0.0)
        base["x0^2"] = (nonlinear_terms.c_y2, 0.0, 0.0)
    for name, values in base.items():
        if name not in columns:
            raise ValueError(f"Missing expected library feature: {name}")
        matrix[:, columns[name]] = values
    return matrix

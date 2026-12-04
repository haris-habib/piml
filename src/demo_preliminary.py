"""Reproducible November 23 synthetic demo. Run ``python -m src.demo_preliminary``."""

from pathlib import Path
import platform

import numpy as np
import pandas as pd
import pysindy as ps
import scipy

from .config import preliminary_config, preliminary_parameters
from .economic_model import NonlinearTerms, ShockParameters, jacobian, rhs, rhs_controlled, rhs_nonlinear
from .evaluation import evaluate_forecasts, state_errors
from .forecasting import fit_linear_benchmark, forecast_identified, forecast_linear_benchmark, persistence_forecast
from .noise_handling import noise_sensitivity_experiment
from .simulation import make_control_schedule, simulate, simulate_many
from .sindy_models import build_sindy_model, coefficient_recovery, fit_sindy, theoretical_coefficients
from .visualization import plot_forecast_comparison, plot_phase_portrait, plot_states


def run_demo(output_dir: Path = Path("outputs")) -> dict[str, object]:
    """Run synthetic stages 1–6 and save preliminary-demo artifacts.

    Args:
        output_dir: Root for generated figures and metric files.
    Returns:
        Fitted models, metric rows, and output path for notebook inspection.
    """
    figures, metrics = output_dir / "figures", output_dir / "metrics"
    figures.mkdir(parents=True, exist_ok=True)
    metrics.mkdir(parents=True, exist_ok=True)
    config, params = preliminary_config(), preliminary_parameters()
    times = np.arange(config.t_start, config.t_end + config.sample_step / 2, config.sample_step)
    eigenvalues = np.linalg.eigvals(jacobian(params))
    if not np.all(np.real(eigenvalues) < 0):
        raise RuntimeError("Illustrative baseline parameters are not stable")

    train = simulate_many(params, config.initial_states, times)
    validation = simulate(params, config.held_out_states[0], times)
    test = simulate(params, config.held_out_states[1], times)
    plot_states(train[0], figures / "synthetic_states.png")
    plot_phase_portrait(train, figures / "synthetic_phase_y_p.png")

    known_derivatives = [np.vstack([rhs(t, x, params) for t, x in zip(path.t, path.x)])
                         for path in train]
    sanity = fit_sindy(build_sindy_model(1, "stlsq", config.optimizer_threshold), train, known_derivatives)
    recovered = fit_sindy(build_sindy_model(1, "stlsq", config.optimizer_threshold), train)
    sanity_metrics = coefficient_recovery(sanity, theoretical_coefficients(sanity.feature_names, params), sanity.feature_names)
    recovery_metrics = coefficient_recovery(recovered, theoretical_coefficients(recovered.feature_names, params), recovered.feature_names)

    nonlinear_terms = NonlinearTerms(c_yp=0.05, c_y2=-0.03)
    nonlinear_train = [simulate(params, state, times, nonlinear_terms=nonlinear_terms)
                       for state in config.initial_states]
    nonlinear_derivatives = [
        np.vstack([rhs_nonlinear(t, x, params, nonlinear_terms)
                   for t, x in zip(path.t, path.x)])
        for path in nonlinear_train
    ]
    nonlinear = fit_sindy(build_sindy_model(2, "stlsq", 0.01),
                          nonlinear_train, nonlinear_derivatives)
    nonlinear_truth = theoretical_coefficients(nonlinear.feature_names, params,
                                                nonlinear_terms=nonlinear_terms)
    nonlinear_metrics = coefficient_recovery(nonlinear, nonlinear_truth,
                                             nonlinear.feature_names)
    nonlinear_test = simulate(params, config.held_out_states[1], times,
                              nonlinear_terms=nonlinear_terms)
    nonlinear_forecast = forecast_identified(nonlinear, nonlinear_test.x[0], times)
    nonlinear_metrics["held_out_trajectory_rmse"] = state_errors(
        nonlinear_test.x, nonlinear_forecast.predicted_x)["trajectory_rmse"]

    forecasts = {
        "SINDy": forecast_identified(recovered, test.x[0], test.t),
        "Linear benchmark": forecast_linear_benchmark(fit_linear_benchmark(train), test.x[0], test.t),
        "Persistence": persistence_forecast(test.x[0], test.t),
    }
    forecast_rows = evaluate_forecasts(test, forecasts, (10, 40, 100, 200))
    pd.DataFrame(forecast_rows).to_csv(metrics / "held_out_forecasts.csv", index=False)
    plot_forecast_comparison(test, forecasts, figures / "held_out_forecasts.png")

    shocks = ShockParameters(b_d=0.6, b_m=0.5)
    kinds = ("pulse", "piecewise", "smooth", "piecewise")
    schedules = tuple(make_control_schedule(times, kind, 1.0, 1.0, config.random_seed + j)
                      for j, kind in enumerate(kinds))
    control_train = simulate_many(params, config.initial_states, times, schedules, shocks)
    control_derivatives = [
        np.vstack([rhs_controlled(t, x, params, u, shocks)
                   for t, x, u in zip(path.t, path.x, path.u)])
        for path in control_train
    ]
    controlled = fit_sindy(build_sindy_model(1, "stlsq", 0.02, use_controls=True),
                           control_train, control_derivatives)
    unseen_schedule = make_control_schedule(times, "smooth", 1.0, -1.0, config.random_seed + 100)
    control_test = simulate(params, config.held_out_states[1], times, unseen_schedule, shocks)
    control_forecast = forecast_identified(controlled, control_test.x[0], times, unseen_schedule)
    control_errors = state_errors(control_test.x, control_forecast.predicted_x)
    plot_forecast_comparison(control_test, {"SINDYc, known future controls": control_forecast},
                             figures / "unseen_control_response.png")

    noise_rows = noise_sensitivity_experiment(train, [validation], [test],
                                               np.array([0.05, 0.15]), (config.random_seed,), params)
    pd.DataFrame(noise_rows).to_csv(metrics / "noise_sensitivity.csv", index=False)
    theoretical = ("dy/dt = -alpha*y + beta*p - beta*q\n"
                   "dp/dt = kappa*y - delta*p\n"
                   "dq/dt = gamma*phi_y*y + gamma*phi_pi*p - gamma*q\n")
    equation_text = ("Theoretical baseline (coefficients in src/config.py):\n" + theoretical +
                     "\nSINDy, true derivatives (sanity check):\n" + "\n".join(sanity.equations) +
                     "\n\nSINDy, numerical derivatives:\n" + "\n".join(recovered.equations) +
                     "\n\nSeparate degree-2 nonlinear variant, true derivatives:\n" +
                     "\n".join(nonlinear.equations) +
                     "\n\nSINDYc, true derivatives and observed external controls:\n" +
                     "\n".join(controlled.equations) + "\n")
    (metrics / "equations.txt").write_text(equation_text, encoding="utf-8")
    pd.DataFrame([{"experiment": "known_derivatives", **sanity_metrics},
                  {"experiment": "numerical_derivatives", **recovery_metrics},
                  {"experiment": "nonlinear_variant", **nonlinear_metrics},
                  {"experiment": "unseen_controls", **control_errors}]).to_csv(
        metrics / "recovery_and_control_metrics.csv", index=False)
    versions = (f"Python {platform.python_version()}\nNumPy {np.__version__}\n"
                f"SciPy {scipy.__version__}\nPandas {pd.__version__}\nPySINDy {ps.__version__}\n")
    (metrics / "environment.txt").write_text(versions, encoding="utf-8")
    print(versions)
    print("Baseline Jacobian eigenvalues:", eigenvalues)
    print(equation_text)
    print("Recovery metrics:", sanity_metrics, recovery_metrics, nonlinear_metrics)
    print("Unseen controlled-trajectory errors:", control_errors)
    print("Saved demo artifacts under", output_dir)
    return {"sanity": sanity, "recovered": recovered, "nonlinear": nonlinear,
            "controlled": controlled,
            "forecast_rows": forecast_rows, "noise_rows": noise_rows,
            "control_errors": control_errors, "output_dir": output_dir}


if __name__ == "__main__":
    run_demo()

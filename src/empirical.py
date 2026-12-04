"""Fit and evaluate quarterly models on the cached, revised FRED snapshot."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .contracts import FloatArray, Trajectory
from .data_loader import split_quarterly_data
from .sindy_models import build_sindy_model, fit_sindy


STATES = ("y", "p", "q")
HORIZONS = (1, 4, 8)
SELECTION_HORIZON = 4
DEGREES = tuple(range(1, 6))
THRESHOLDS = (0.0, 0.15, 0.3, 0.6, 0.9, 1.2, 1.8, 2.5, 3.5, 4.5)
VAR_ORDERS = tuple(range(1, 9))
RIDGE_ALPHA = 0.01
Step = Callable[[FloatArray], FloatArray]


@dataclass(frozen=True)
class QuarterlyModel:
    """One quarter transition in original units, with its reported equations."""

    name: str
    step: Step
    equations: tuple[str, ...]
    degree: int = 1
    threshold: float | None = None
    active: int | None = None
    lags: int = 1
    feature_count: int | None = None
    retained_degree: int | None = None
    interactions: int | None = None


def _state_matrix(data: pd.DataFrame) -> FloatArray:
    states = data.loc[:, list(STATES)].to_numpy(dtype=float)
    if not np.isfinite(states).all():
        raise ValueError("Quarterly states must be finite")
    return states


def _term_name(powers: FloatArray) -> str:
    terms = [f"z_{state}[t]" + (f"^{power}" if power > 1 else "")
             for state, power in zip(STATES, powers) if power]
    return " * ".join(terms) or "1"


def _equations(coordinates: tuple[str, ...], coefficients: FloatArray, terms: list[str]) -> tuple[str, ...]:
    result = []
    for state, row in zip(coordinates, coefficients):
        expression = " ".join(f"{value:+.9g}" + (f" * {term}" if term != "1" else "")
                              for term, value in zip(terms, row) if value != 0)
        result.append(f"{state}[t+1] = {expression or '0'}")
    return tuple(result)


def _fit_sparse(states: FloatArray, center: FloatArray, scale: FloatArray,
                *, degree: int, threshold: float) -> QuarterlyModel:
    trajectory = Trajectory(np.arange(len(states), dtype=float), states)
    model = build_sindy_model(degree, "stlsq", threshold, discrete_time=True, include_bias=True,
                              normalize_columns=True, ridge_alpha=RIDGE_ALPHA)
    fit = fit_sindy(model, [trajectory])
    powers = model.feature_library.powers_
    names = [_term_name(row) for row in powers]
    coefficients = fit.coefficients.copy()
    active = coefficients != 0
    retained_degree = int(np.max(powers.sum(axis=1)[active.any(axis=0)], initial=0))
    equations = _equations(tuple(f"z_{state}" for state in STATES), coefficients, names)
    if retained_degree <= 1:
        lookup = dict(zip(map(tuple, powers), coefficients.T))
        affine = np.column_stack([lookup[key] for key in ((1, 0, 0), (0, 1, 0), (0, 0, 1))])
        original_matrix = scale[:, None] * affine / scale[None, :]
        original_bias = center + scale * lookup[(0, 0, 0)] - original_matrix @ center
        original = np.column_stack((original_bias, original_matrix))
        equations += ("Equivalent equations in original percentage-point units:", *_equations(
            STATES, original, ["1", *[f"{state}[t]" for state in STATES]],
        ))

    def step(state: FloatArray) -> FloatArray:
        z = (state - center) / scale
        features = np.prod(z[None, :] ** powers, axis=1)
        return (coefficients @ features) * scale + center

    return QuarterlyModel(f"SINDy degree {degree}", step, equations, degree, threshold,
                          int(active.sum()), feature_count=len(powers),
                          retained_degree=retained_degree,
                          interactions=int(active[:, np.count_nonzero(powers, axis=1) > 1].sum()))


def fit_affine_benchmark(train: pd.DataFrame, lags: int = 1) -> QuarterlyModel:
    """Fit an unrestricted VAR with intercept from training lag vectors."""
    states = _state_matrix(train)
    if lags < 1 or len(states) - lags <= 1 + len(STATES) * lags:
        raise ValueError("VAR order must leave more training rows than coefficients per equation")
    # Columns: intercept, all states one quarter back, then two quarters back, etc.
    design = np.column_stack([np.ones(len(states) - lags)] + [
        states[lags - lag:len(states) - lag] for lag in range(1, lags + 1)
    ])
    weights = np.linalg.lstsq(design, states[lags:], rcond=None)[0]

    def step(state: FloatArray) -> FloatArray:
        history = np.atleast_2d(state)
        return weights[0] + history[::-1].ravel() @ weights[1:]

    predictors = [f"{name}[t]" if lag == 0 else f"{name}[t-{lag}]"
                  for lag in range(lags) for name in STATES]
    equations = tuple(f"{name}[t+1] = {row[0]:.5g} " + " ".join(
        f"{value:+.5g} {predictor}" for predictor, value in zip(predictors, row[1:])
    ) for name, row in zip(STATES, weights.T))
    return QuarterlyModel(f"VAR({lags})", step, equations, lags=lags)


def fit_ar1_benchmark(train: pd.DataFrame) -> QuarterlyModel:
    """Fit an intercept and one own-lag slope per state in original units."""
    states = _state_matrix(train)
    if len(states) < 3:
        raise ValueError("AR(1) requires at least two training transitions")
    coefficients = []
    for series in states.T:
        design = np.column_stack((np.ones(len(series) - 1), series[:-1]))
        coefficients.append(np.linalg.lstsq(design, series[1:], rcond=None)[0])
    intercepts, slopes = np.asarray(coefficients).T

    def step(state: FloatArray) -> FloatArray:
        return intercepts + slopes * state

    equations = tuple(f"{name}[t+1] = {bias:.9g} {slope:+.9g} * {name}[t]"
                      for name, bias, slope in zip(STATES, intercepts, slopes))
    return QuarterlyModel("Separate AR(1)", step, equations)


def rolling_predictions(
    model: QuarterlyModel, origin: pd.Series | pd.DataFrame, period: pd.DataFrame,
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.DataFrame:
    """Score forecasts from each observed origin, using only past and present states."""
    if not horizons or min(horizons) < 1 or max(horizons) > len(period):
        raise ValueError("Horizons must fit inside the evaluation period")
    initial_frame = origin.to_frame().T if isinstance(origin, pd.Series) else origin
    initial_frame = initial_frame.tail(model.lags)
    expected = pd.period_range(period.index[0] - model.lags, periods=model.lags, freq="Q-DEC")
    if not expected.equals(pd.PeriodIndex(initial_frame.index, freq="Q-DEC")):
        raise ValueError("Provide consecutive observed lags immediately before the evaluation period")
    actual = _state_matrix(period)
    observations = np.vstack((_state_matrix(initial_frame), actual))
    dates = period.index.insert(0, initial_frame.index[-1])
    records = []
    for i in range(len(actual)):
        history = observations[i:i + model.lags].copy()
        predicted = history[-1]
        for horizon in range(1, min(max(horizons), len(actual) - i) + 1):
            if np.isfinite(predicted).all():
                with np.errstate(over="ignore", invalid="ignore"):
                    predicted = np.asarray(model.step(history[0] if model.lags == 1 else history), dtype=float)
                if predicted.shape != (3,) or not np.isfinite(predicted).all() or np.max(np.abs(predicted)) > 1e6:
                    predicted = np.full(3, np.nan)
                history = np.vstack((history[1:], predicted))
            if horizon in horizons:
                records.append({"model": model.name, "horizon_quarters": horizon,
                                "origin": str(dates[i]), "target": str(dates[i + horizon]),
                                **{f"actual_{n}": v for n, v in zip(STATES, actual[i + horizon - 1])},
                                **{f"predicted_{n}": v for n, v in zip(STATES, predicted)}})
    return pd.DataFrame.from_records(records)


def summarize_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compute errors by model and horizon while retaining failure counts."""
    rows = []
    for (model, horizon), group in predictions.groupby(["model", "horizon_quarters"], sort=False):
        error = (group[[f"predicted_{n}" for n in STATES]].to_numpy()
                 - group[[f"actual_{n}" for n in STATES]].to_numpy())
        failed = int((~np.isfinite(error).all(axis=1)).sum())
        row = {"model": model, "horizon_quarters": horizon, "forecasts": len(group), "failed": failed}
        # A partial set is not comparable to the full set of benchmark origins.
        row["trajectory_rmse"] = float(np.sqrt(np.mean(error ** 2))) if not failed else np.nan
        for index, state in enumerate(STATES):
            row[f"rmse_{state}"] = float(np.sqrt(np.mean(error[:, index] ** 2))) if not failed else np.nan
            row[f"mae_{state}"] = float(np.mean(np.abs(error[:, index]))) if not failed else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _select_sindy(train: pd.DataFrame, validation: pd.DataFrame):
    raw = _state_matrix(train)
    center = raw.mean(axis=0)
    scale = raw.std(axis=0)
    if np.any(scale == 0):
        raise ValueError("Every training state needs positive variance for standardization")
    states = (raw - center) / scale
    winners = []
    scores = []
    interacting_model = None
    for degree in DEGREES:
        candidates = []
        for threshold in THRESHOLDS:
            model = _fit_sparse(states, center, scale, degree=degree, threshold=threshold)
            forecasts = rolling_predictions(model, train.iloc[-1], validation, (SELECTION_HORIZON,))
            metrics = summarize_predictions(forecasts).iloc[0].to_dict()
            scores.append({**metrics, "family": "SINDy", "degree": degree, "threshold": threshold,
                           "candidate_features": model.feature_count, "active_coefficients": model.active,
                           "highest_retained_degree": model.retained_degree,
                           "active_interactions": model.interactions,
                           "selected_for_degree": False, "selected_interaction_fit": False, "selected": False})
            if not metrics["failed"]:
                candidates.append((metrics["trajectory_rmse"], model.active, len(scores) - 1, model))
        if not candidates:
            raise RuntimeError(f"No degree-{degree} SINDy candidate completed the validation forecast")
        degree_winner = min(candidates, key=lambda candidate: candidate[:3])
        scores[degree_winner[2]]["selected_for_degree"] = True
        winners.append(degree_winner)
        if degree == DEGREES[-1]:
            interacting = [candidate for candidate in candidates if candidate[3].interactions]
            if interacting:
                interaction_winner = min(interacting, key=lambda candidate: candidate[:3])
                scores[interaction_winner[2]]["selected_interaction_fit"] = True
                if interaction_winner[2] != degree_winner[2]:
                    interacting_model = replace(interaction_winner[3], name="SINDy degree 5 (interactions)")
    _, _, index, winner = min(winners, key=lambda candidate: candidate[:3])
    scores[index]["selected"] = True
    return winner, [candidate[3] for candidate in winners], interacting_model, scores, center, scale


def _select_var(train: pd.DataFrame, validation: pd.DataFrame):
    scores = []
    candidates = []
    for lags in VAR_ORDERS:
        model = fit_affine_benchmark(train, lags)
        forecasts = rolling_predictions(model, train, validation, (SELECTION_HORIZON,))
        metrics = summarize_predictions(forecasts).iloc[0].to_dict()
        scores.append({**metrics, "family": "VAR", "lag_order": lags, "selected": False})
        if not metrics["failed"]:
            candidates.append((metrics["trajectory_rmse"], lags, len(scores) - 1, model))
    if not candidates:
        raise RuntimeError("No VAR order completed the validation forecast")
    _, _, index, winner = min(candidates, key=lambda candidate: candidate[:2])
    scores[index]["selected"] = True
    return winner, scores


def _save_plots(data: pd.DataFrame, train: pd.DataFrame, validation: pd.DataFrame,
                predictions: pd.DataFrame, destination: Path) -> None:
    labels = ("Output gap (pp)", "Inflation deviation (pp)", "Policy rate deviation (pp)")
    destination.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True, layout="constrained")
    x = data.index.to_timestamp()
    for state, label, ax in zip(STATES, labels, axes):
        ax.plot(x, data[state], color="black", linewidth=1)
        for boundary in (train.index[-1] + 1, validation.index[-1] + 1):
            ax.axvline(boundary.start_time, color="0.5", linestyle="--", linewidth=0.9)
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[0].set_title("FRED quarterly states | train, validation, and test")
    fig.savefig(destination / "empirical_states.png", dpi=160)
    plt.close(fig)

    selected = predictions[predictions["horizon_quarters"] == SELECTION_HORIZON]
    models: list[tuple[str, pd.DataFrame]] = []
    state_columns = [f"predicted_{state}" for state in STATES]
    for name, forecasts in selected.groupby("model", sort=False):
        for index, (label, previous) in enumerate(models):
            if (forecasts["target"].tolist() == previous["target"].tolist()
                    and np.array_equal(forecasts[state_columns], previous[state_columns], equal_nan=True)):
                models[index] = (f"{label} / {name}", previous)
                break
        else:
            models.append((name, forecasts))
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, layout="constrained")
    for state, label, ax in zip(STATES, labels, axes):
        reference = models[0][1]
        actual_time = pd.PeriodIndex(reference["target"], freq="Q-DEC").to_timestamp()
        ax.plot(actual_time, reference[f"actual_{state}"], color="black", linewidth=1.7, label="Observed")
        linestyles = ("--", ":", "-.", "--")
        for index, (name, forecasts) in enumerate(models):
            linestyle = linestyles[index % len(linestyles)]
            time = pd.PeriodIndex(forecasts["target"], freq="Q-DEC").to_timestamp()
            ax.plot(time, forecasts[f"predicted_{state}"], linestyle=linestyle, linewidth=1.2, label=name)
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[0].set_title("Four-quarter forecasts by target quarter")
    axes[0].legend(ncol=2, fontsize=8)
    fig.savefig(destination / "empirical_forecasts.png", dpi=160)
    plt.close(fig)


def run_empirical(
    input_path: Path, output_dir: Path, *, train_end: str = "2007Q4", validation_end: str = "2016Q4",
) -> pd.DataFrame:
    """Select sparse fits on validation data and score fixed models on the test era."""
    data = pd.read_csv(input_path, float_precision="round_trip").set_index("quarter")
    data.index = pd.PeriodIndex(data.index, freq="Q-DEC", name="quarter")
    _state_matrix(data)
    train, validation, test = split_quarterly_data(data, train_end, validation_end)
    if len(train) < 57 or len(validation) < SELECTION_HORIZON or len(test) < max(HORIZONS):
        raise ValueError("Need at least 57 training, 4 validation, and 8 test quarters")

    selected, degree_models, interacting, sindy_scores, center, scale = _select_sindy(train, validation)
    var, var_scores = _select_var(train, validation)
    ar1 = fit_ar1_benchmark(train)
    persistence = QuarterlyModel("Persistence", lambda state: state, tuple(f"{n}[t+1] = {n}[t]" for n in STATES))
    models = [persistence, var, ar1, replace(selected, name=f"{selected.name} (selected)")]
    if selected.degree != DEGREES[-1]:
        models.append(degree_models[-1])
    if interacting is not None:
        models.append(interacting)
    history = pd.concat([train, validation])
    predictions = pd.concat([rolling_predictions(model, history, test) for model in models], ignore_index=True)
    metrics = summarize_predictions(predictions)

    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sindy_scores + var_scores).to_csv(metrics_dir / "empirical_validation.csv", index=False)
    predictions.to_csv(metrics_dir / "empirical_test_predictions.csv", index=False)
    metrics.to_csv(metrics_dir / "empirical_test_metrics.csv", index=False)
    split_lines = [f"{name}: {part.index[0]} to {part.index[-1]} ({len(part)} quarters)"
                   for name, part in zip(("Train", "Validation", "Test"), (train, validation, test))]
    var_block = "\n".join([f"{var.name}, selected linear benchmark (original percentage-point units)", *var.equations])
    reported_fits = degree_models + ([interacting] if interacting is not None else [])
    sparse_blocks = ["\n".join([
        f"{model.name}{' (selected)' if model is selected else ''}",
        f"STLSQ threshold {model.threshold}; {model.feature_count} features per equation; "
        f"{model.active} active coefficients, including {model.interactions} cross-variable products; "
        f"highest retained degree {model.retained_degree}.", *model.equations,
    ]) for model in reported_fits]
    (metrics_dir / "empirical_equations.txt").write_text("\n".join([
        "Quarterly FRED equation and forecast comparison", *split_lines,
        "Selection: 4-quarter rolling validation RMSE. Each candidate is fitted once on training and frozen.",
        "Discrete SINDy: all monomials through degree 5 were considered, including interactions and a constant.",
        "Interaction comparison: lowest validation RMSE among degree-five candidates retaining mixed products.",
        f"STLSQ support selection uses unit-norm feature columns and ridge alpha {RIDGE_ALPHA}.",
        f"Linear VAR lag orders considered: {VAR_ORDERS[0]} to {VAR_ORDERS[-1]} quarters.",
        "Test origins may use observed earlier test states. Forecasts never use intervening observations within an origin.",
        "Revised data and observation dates. This is not a real-time or causal evaluation.",
        "", var_block, "", "Separate AR(1), OLS in original units", *ar1.equations,
        "", "Persistence", *persistence.equations, "",
        "SINDy coordinates: z_x = (x - training mean) / training standard deviation (population).",
        *[f"z_{name} = ({name} - ({mu:.12g})) / {sigma:.12g}"
          for name, mu, sigma in zip(STATES, center, scale)], "",
        *[f"{block}\n" for block in sparse_blocks],
    ]), encoding="utf-8")
    shown = predictions[predictions["model"] != interacting.name] if interacting is not None else predictions
    _save_plots(data, train, validation, shown, output_dir / "figures")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/us_macro_quarterly.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--train-end", default="2007Q4")
    parser.add_argument("--validation-end", default="2016Q4")
    args = parser.parse_args()
    metrics = run_empirical(args.input, args.output_dir, train_end=args.train_end, validation_end=args.validation_end)
    print(metrics[["model", "horizon_quarters", "forecasts", "failed", "trajectory_rmse"]].to_string(index=False))


if __name__ == "__main__":
    main()

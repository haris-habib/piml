"""Reusable, saved scientific figures for the demonstration."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .contracts import ForecastResult, Trajectory
from .taylor_curve import PolicyVariance


def plot_states(trajectory: Trajectory, output_path: Path) -> None:
    """Save clean [y, p, q] time series with quarter and unit labels.

    Args:
        trajectory: One synthetic or observed trajectory.
        output_path: Descriptive PNG or PDF target under outputs/figures.
    Returns:
        None; writes the figure to output_path.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    for j, label in enumerate(("Output gap y (pp)", "Inflation deviation p (pp)", "Policy-rate deviation q (pp)")):
        axes[j].plot(trajectory.t, trajectory.x[:, j], color="tab:blue")
        axes[j].set_ylabel(label)
        axes[j].grid(alpha=0.25)
    axes[-1].set_xlabel("Time (quarters)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_phase_portrait(
    trajectories: list[Trajectory], output_path: Path
) -> None:
    """Save a two-state phase portrait across multiple starts.

    Args:
        trajectories: State trajectories using the common [y, p, q] order.
        output_path: Figure destination.
    Returns:
        None; saves a labeled phase plot.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    for j, path in enumerate(trajectories):
        ax.plot(path.x[:, 0], path.x[:, 1], label=f"Start {j + 1}")
        ax.scatter(path.x[0, 0], path.x[0, 1], s=30)
    ax.set(xlabel="Output gap y (pp)", ylabel="Inflation deviation p (pp)",
           title="IS–Phillips–Taylor phase portrait")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_forecast_comparison(
    actual: Trajectory, forecasts: dict[str, ForecastResult], output_path: Path
) -> None:
    """Save aligned actual-versus-forecast plots for y, p, and q.

    Args:
        actual: Held-out reference trajectory.
        forecasts: Named predictions, with scenario controls labeled.
        output_path: Figure destination.
    Returns:
        None; saves all three state comparisons.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for j, label in enumerate(("y", "p", "q")):
        axes[j].plot(actual.t, actual.x[:, j], color="black", label="Ground truth")
        for name, forecast in forecasts.items():
            axes[j].plot(forecast.t, forecast.predicted_x[:, j], linestyle="--", label=name)
        axes[j].set_ylabel(f"{label} (pp)")
        axes[j].grid(alpha=0.25)
    axes[0].legend()
    axes[-1].set_xlabel("Time (quarters)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_taylor_curve(
    policies: list[PolicyVariance], efficient: list[bool], output_path: Path,
    *, baseline: PolicyVariance | None = None,
) -> None:
    """Save feasible variance pairs and highlight Pareto-efficient policies.

    Args:
        policies: Variance and stability records for the policy grid.
        efficient: Boolean mask in the same order.
        output_path: Figure destination.
        baseline: Optional reference policy to highlight.
    Returns:
        None; writes labeled Var(y) versus Var(p) plot.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(policies) != len(efficient):
        raise ValueError("Each policy needs one Pareto mask entry")
    feasible = [(item, flag) for item, flag in zip(policies, efficient)
                if item.stable and np.isfinite([item.var_y, item.var_p]).all()]
    efficient_items = [item for item, flag in feasible if flag]
    distinct_points = {(item.var_y, item.var_p) for item in efficient_items}
    zoom = len(distinct_points) > 1
    fig, axes = plt.subplots(1, 2 if zoom else 1, figsize=(11 if zoom else 7, 4.7),
                             squeeze=False, layout="constrained")
    ax = axes[0, 0]
    ax.scatter([item.var_y for item, _ in feasible], [item.var_p for item, _ in feasible],
               s=13, alpha=0.45, color="0.5", label="Stable policies")
    if efficient_items:
        ax.scatter([item.var_y for item in efficient_items], [item.var_p for item in efficient_items],
                   marker="o", s=32, color="black", label="Pareto efficient on the grid", zorder=3)
    if baseline is not None and baseline.stable:
        ax.scatter(baseline.var_y, baseline.var_p, marker="D", s=60, facecolors="white", edgecolors="black",
                   label="Baseline policy", zorder=4)
    ax.set(xlabel="Output gap variance (pp²)", ylabel="Inflation variance (pp²)", title="All stable policies")
    if feasible and min(min(item.var_y, item.var_p) for item, _ in feasible) > 0:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend()
    if zoom:
        detail = axes[0, 1]
        frontier_y, frontier_p = zip(*sorted(distinct_points))
        detail.scatter(frontier_y, frontier_p, color="black", s=22)
        detail.scatter([frontier_y[0], frontier_y[-1]], [frontier_p[0], frontier_p[-1]],
                       s=85, facecolors="none", edgecolors="black")
        detail.annotate("Minimum output variance", (frontier_y[0], frontier_p[0]),
                        xytext=(9, 0), textcoords="offset points", va="center", fontsize=8)
        detail.annotate("Minimum inflation variance", (frontier_y[-1], frontier_p[-1]),
                        xytext=(-9, 0), textcoords="offset points", va="center", ha="right", fontsize=8)
        detail.set(xlabel="Output gap variance (pp²)", ylabel="Inflation variance (pp²)",
                   title="Pareto frontier (linear scales)")
        detail.margins(x=0.14, y=0.12)
        detail.ticklabel_format(style="plain", useOffset=False)
        detail.grid(alpha=0.25)
    fig.suptitle("Taylor curve | Common simulated shocks")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

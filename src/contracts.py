"""Shared array conventions and result containers.

Time is measured in quarters. State columns are always [y, p, q], in
percentage points, with p = inflation - target and q = nominal policy rate
- (reference real rate + inflation target). Control columns are [u_d, u_m].
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Trajectory:
    """One path with times (n,), states (n, 3), and optional controls (n, 2)."""

    t: FloatArray
    x: FloatArray
    u: FloatArray | None = None


@dataclass(frozen=True)
class Observations:
    """Noisy states (n, 3) paired with their clean synthetic trajectory."""

    source: Trajectory
    observed_x: FloatArray


@dataclass(frozen=True)
class IdentificationResult:
    """Fitted SINDy object plus interpretable, state-ordered coefficients.

    coefficients has shape (3, number of features). The feature order is
    exactly feature_names. Equations are ordered by [y, p, q] outputs;
    their left-hand sides are derivatives or next-quarter states according
    to the fitted continuous/discrete-time model.
    """

    model: Any
    feature_names: tuple[str, ...]
    coefficients: FloatArray
    equations: tuple[str, str, str]


@dataclass(frozen=True)
class ForecastResult:
    """Forecast times and predicted states, optionally with held-out truth.

    t has shape (n,); predicted_x and optional actual_x have shape (n, 3).
    """

    t: FloatArray
    predicted_x: FloatArray
    actual_x: FloatArray | None = None

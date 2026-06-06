"""Budget optimizer: maximize total incremental effect subject to budget constraint."""

from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from optimization.marginal_roi import total_effect


def optimize_budget(
    budget: float,
    channels: list[str],
    k_values: list[float],
    roi_means: list[float],
    min_bounds: dict[str, float] | None = None,
    max_bounds: dict[str, float] | None = None,
) -> dict[str, float]:
    """
    Allocate budget across channels to maximize total incremental effect.

    Uses SLSQP optimization.

    Returns dict: channel → optimal spend
    """
    C = len(channels)
    if min_bounds is None:
        min_bounds = {ch: 0.0 for ch in channels}
    if max_bounds is None:
        max_bounds = {ch: budget for ch in channels}

    bounds = [
        (min_bounds.get(ch, 0.0), max_bounds.get(ch, budget))
        for ch in channels
    ]

    def neg_total_effect(x: np.ndarray) -> float:
        return -sum(
            total_effect(x[i], k_values[i], roi_means[i])
            for i in range(C)
        )

    constraints = [{"type": "eq", "fun": lambda x: x.sum() - budget}]
    x0 = np.full(C, budget / C)

    result = minimize(
        neg_total_effect,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 1000},
    )

    return {ch: float(result.x[i]) for i, ch in enumerate(channels)}

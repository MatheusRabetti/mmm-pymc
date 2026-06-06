"""
Baseline (intercept) model — organic demand with GP drift and trend.

intercept_t = lb + (ub - lb) * sigmoid(mean + trend * t_norm + GP_mz_t)
"""

from __future__ import annotations
import numpy as np
import pymc as pm
import pytensor.tensor as pt
from model.gp import mean_zero_grw


def build_baseline(
    name: str,
    T: int,
    lb: float,
    ub: float,
    t_index: np.ndarray | None = None,
    sigma_prior: float = 0.5,
) -> pt.TensorVariable:
    """
    Build a bounded, time-varying baseline demand component.

    intercept_t = lb + (ub - lb) * sigmoid(mean + trend * t_norm + GP_mz_t)

    Args:
        name: variable name prefix
        T: time steps
        lb: minimum plausible daily demand (organic floor)
        ub: maximum plausible daily demand (no-ad ceiling)
        t_index: normalized time array in [0, 1], shape (T,). Defaults to linspace.
        sigma_prior: GP sigma prior scale
    """
    if t_index is None:
        t_index = np.linspace(0.0, 1.0, T)

    mu_baseline = pm.Normal(f"{name}_mu", mu=0.0, sigma=1.5)
    trend_coef = pm.Normal(f"{name}_trend", mu=0.3, sigma=0.5)
    gp_mz = mean_zero_grw(f"{name}_gp", T=T, sigma_prior=sigma_prior)

    z = mu_baseline + trend_coef * t_index + gp_mz
    baseline = pm.Deterministic(name, lb + (ub - lb) * pm.math.invlogit(z))
    return baseline

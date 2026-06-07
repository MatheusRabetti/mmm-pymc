"""
Baseline (intercept) model — organic demand with GP drift, trend, and optional macro effects.

intercept_t = lb + (ub - lb) * sigmoid(mean + trend * t_norm + GP_mz_t + macro_effect_t)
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
    macro_series: np.ndarray | None = None,
) -> pt.TensorVariable:
    """
    Build a bounded, time-varying baseline demand component.

    intercept_t = lb + (ub - lb) * sigmoid(mu + trend*t + GP_mz_t [+ macro_effect_t])

    Args:
        name: variable name prefix
        T: time steps
        lb: minimum plausible daily demand (organic floor)
        ub: maximum plausible daily demand (no-ad ceiling)
        t_index: normalized time array in [0, 1], shape (T,). Defaults to linspace.
        sigma_prior: GP sigma prior scale
        macro_series: optional (T, K) array of macro variables.
                      Columns: [consumer_confidence, interest_rate, ...].
                      Each column is normalized to zero mean / unit std internally.
    """
    if t_index is None:
        t_index = np.linspace(0.0, 1.0, T)

    mu_baseline = pm.Normal(f"{name}_mu", mu=0.0, sigma=1.5)
    trend_coef  = pm.Normal(f"{name}_trend", mu=0.3, sigma=0.5)
    gp_mz       = mean_zero_grw(f"{name}_gp", T=T, sigma_prior=sigma_prior)

    z = mu_baseline + trend_coef * t_index + gp_mz

    if macro_series is not None:
        K = macro_series.shape[1]
        macro_norm = (macro_series - macro_series.mean(axis=0)) / (macro_series.std(axis=0) + 1e-8)
        macro_tensor = pt.as_tensor_variable(macro_norm)  # (T, K)
        macro_betas = pm.Normal(f"{name}_macro_betas", mu=0.0, sigma=0.1, shape=K)
        z = z + pt.dot(macro_tensor, macro_betas)

    baseline = pm.Deterministic(name, lb + (ub - lb) * pm.math.invlogit(z))
    return baseline

"""
GP components for time-varying MMM parameters.

Provides two GP flavors:
- mean_zero_grw(): plain random-walk drift (used for baseline and indirect effects)
- mean_zero_locally_periodic_gp(): GRW drift + Fourier seasonal (for channel betas)

The locally-periodic kernel captures three intuitions:
  "Today is like yesterday"       → GRW drift
  "Today is like one year ago"    → Fourier seasonal features (period=365 days)
  "More like 1yr ago than 2yr"    → decaying via learned amplitude sigma_seasonal

Both walks use a NON-CENTERED parameterization (cumulative sum of standard
normals scaled by a learned sigma) to avoid Neal's funnel, and the innovation
scale is normalized by sqrt(T) so `sigma_prior` is the *total* drift budget over
the whole series (logit space), not a per-step rate that compounds with T.
"""

from __future__ import annotations
import numpy as np
import pymc as pm
import pytensor.tensor as pt


def mean_zero_grw(name: str, T: int, sigma_prior: float = 0.3) -> pt.TensorVariable:
    """
    Mean-zero random-walk drift, non-centered.

    total drift SD over the series ≈ sigma (HalfNormal(sigma_prior)).
    """
    sigma = pm.HalfNormal(f"{name}_sigma", sigma=sigma_prior)
    innov = pm.Normal(f"{name}_innov", mu=0.0, sigma=1.0, shape=T)
    walk = pt.cumsum(innov) * (sigma / np.sqrt(T))   # non-centered; cumulative SD ≈ sigma
    return pm.Deterministic(name, walk - walk.mean())


def mean_zero_locally_periodic_gp(
    name: str,
    T: int,
    doy: np.ndarray,
    sigma_drift: float = 0.3,
    sigma_seasonal: float = 1.0,
    n_harmonics: int = 2,
) -> pt.TensorVariable:
    """
    Locally-periodic GP: non-centered GRW drift + Fourier seasonal, mean-zero.

    Captures:
      "Today is like yesterday"    → GRW drift component (total SD ≈ sigma_drift)
      "Today is like one year ago" → Fourier seasonal (period=365 days)

    Args:
        name: variable prefix
        T: number of time steps
        doy: (T,) array of day-of-year values (0–364)
        sigma_drift: prior scale for TOTAL drift over the series (logit space)
        sigma_seasonal: prior scale for Fourier amplitude std
        n_harmonics: number of sin/cos pairs (2 = annual + semi-annual)
    """
    # ── Local drift (non-centered GRW) ────────────────────────────────
    sigma_d = pm.HalfNormal(f"{name}_sigma_drift", sigma=sigma_drift)
    innov   = pm.Normal(f"{name}_innov", mu=0.0, sigma=1.0, shape=T)
    grw     = pt.cumsum(innov) * (sigma_d / np.sqrt(T))   # cumulative SD ≈ sigma_d

    # ── Annual Fourier seasonal ────────────────────────────────────────
    t_rel = doy.astype(float) / 365.0
    fourier_cols = []
    for k in range(1, n_harmonics + 1):
        fourier_cols.append(np.sin(2 * np.pi * k * t_rel))
        fourier_cols.append(np.cos(2 * np.pi * k * t_rel))
    fourier_matrix = np.stack(fourier_cols, axis=1).astype(np.float64)  # (T, 2*n_harmonics)

    sigma_s = pm.HalfNormal(f"{name}_sigma_seasonal", sigma=sigma_seasonal)
    seasonal_betas = pm.Normal(f"{name}_seasonal_betas", mu=0.0, sigma=sigma_s,
                                shape=2 * n_harmonics)
    seasonal = pt.dot(pt.as_tensor_variable(fourier_matrix), seasonal_betas)  # (T,)

    # ── Combine and project to mean-zero ──────────────────────────────
    combined = grw + seasonal
    return pm.Deterministic(name, combined - combined.mean())


def dynamic_parameter(
    name: str,
    T: int,
    lb: float,
    ub: float,
    sigma_prior: float = 0.3,
    global_mean: pt.TensorLike | None = None,
    doy: np.ndarray | None = None,
    use_locally_periodic: bool = False,
    log_scale: bool = False,
) -> pt.TensorVariable:
    """
    Build a time-varying parameter bounded in [lb, ub] (or [exp(lb), exp(ub)] if log_scale).

    Formula:
      z_t = (1-p)*w + p * GP_t
      theta_t = lb + (ub - lb) * sigmoid(z_t)         [linear scale]
      theta_t = exp(lb + (ub - lb) * sigmoid(z_t))     [log scale]

    Args:
        name: variable prefix
        T: time steps
        lb: lower bound (in log-space when log_scale=True)
        ub: upper bound (in log-space when log_scale=True)
        sigma_prior: total drift budget for the GP (logit space)
        global_mean: optional pre-sampled global level
        doy: (T,) day-of-year — required when use_locally_periodic=True
        use_locally_periodic: if True, use GRW drift + Fourier seasonal GP
        log_scale: if True, apply exp() wrapper (lb/ub interpreted as log-space)
    """
    if global_mean is None:
        global_mean = pm.Normal(f"{name}_global", mu=0.0, sigma=1.0)

    variability = pm.Beta(f"{name}_p", alpha=2.0, beta=5.0)

    if use_locally_periodic and doy is not None:
        gp = mean_zero_locally_periodic_gp(
            f"{name}_gp", T=T, doy=doy,
            sigma_drift=sigma_prior, sigma_seasonal=sigma_prior,
        )
    else:
        gp = mean_zero_grw(f"{name}_gp", T=T, sigma_prior=sigma_prior)

    z = (1 - variability) * global_mean + variability * gp

    if log_scale:
        theta = pm.Deterministic(name, pm.math.exp(lb + (ub - lb) * pm.math.invlogit(z)))
    else:
        theta = pm.Deterministic(name, lb + (ub - lb) * pm.math.invlogit(z))
    return theta

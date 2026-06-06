"""
Mean-zero GP component implemented as a projected GaussianRandomWalk.

The GRW provides a practical approximation to a GP with random-walk covariance.
Mean-zero constraint is enforced by subtracting the mean of the walk.

Dynamic parameter formula (from spec):
  z_t = (1-p)*w + p * GP_mz_t
  theta_t = lb + (ub - lb) * sigmoid(z_t)
"""

from __future__ import annotations
import numpy as np
import pymc as pm
import pytensor.tensor as pt


def mean_zero_grw(name: str, T: int, sigma_prior: float = 0.3) -> pt.TensorVariable:
    """
    Sample a mean-zero GRW component.

    Returns a (T,) tensor with sum == 0 exactly (after centering).
    """
    sigma = pm.HalfNormal(f"{name}_sigma", sigma=sigma_prior)
    grw_raw = pm.GaussianRandomWalk(f"{name}_raw", sigma=sigma, shape=T)
    grw_mz = pm.Deterministic(name, grw_raw - grw_raw.mean())
    return grw_mz


def dynamic_parameter(
    name: str,
    T: int,
    lb: float,
    ub: float,
    sigma_prior: float = 0.3,
    global_mean: pt.TensorLike | None = None,
) -> pt.TensorVariable:
    """
    Build a time-varying parameter bounded in [lb, ub].

    Formula:
      z_t = global_w + p * GP_mz_t
      theta_t = lb + (ub - lb) * sigmoid(z_t)
    """
    if global_mean is None:
        global_mean = pm.Normal(f"{name}_global", mu=0.0, sigma=1.0)

    variability = pm.Beta(f"{name}_p", alpha=2.0, beta=5.0)
    gp_mz = mean_zero_grw(f"{name}_gp", T=T, sigma_prior=sigma_prior)

    z = (1 - variability) * global_mean + variability * gp_mz
    theta = pm.Deterministic(name, lb + (ub - lb) * pm.math.invlogit(z))
    return theta

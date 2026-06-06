import numpy as np
import pymc as pm
import pytest
from model.gp import mean_zero_grw, dynamic_parameter

def test_mean_zero_grw_returns_tensor():
    with pm.Model():
        gp = mean_zero_grw("test_gp", T=20, sigma_prior=0.3)
    assert gp is not None

def test_mean_zero_grw_zero_sum():
    """Prior predictive: sum(GP_mz) == 0 exactly (by construction)."""
    with pm.Model():
        gp = mean_zero_grw("gp", T=30, sigma_prior=0.3)
        idata = pm.sample_prior_predictive(draws=500, random_seed=0)
    gp_samples = idata.prior["gp"].values  # shape (1, 500, 30)
    sums = gp_samples.sum(axis=-1)
    np.testing.assert_allclose(sums, 0.0, atol=1e-6)

def test_dynamic_parameter_in_bounds():
    """theta_t must stay within [lb, ub]."""
    with pm.Model():
        theta = dynamic_parameter("theta", T=50, lb=0.5, ub=5.0, sigma_prior=0.3)
        idata = pm.sample_prior_predictive(draws=200, random_seed=1)
    vals = idata.prior["theta"].values
    assert (vals >= 0.5).all()
    assert (vals <= 5.0).all()

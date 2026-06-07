import numpy as np
import pymc as pm
import pytest
from model.gp import mean_zero_grw, dynamic_parameter, mean_zero_locally_periodic_gp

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


def test_locally_periodic_gp_zero_sum():
    """Sum of GP_LP must equal zero (mean-zero constraint)."""
    T = 365
    doy = np.arange(T) % 365
    with pm.Model():
        gp = mean_zero_locally_periodic_gp("lp", T=T, doy=doy)
        idata = pm.sample_prior_predictive(draws=200, random_seed=10)
    sums = idata.prior["lp"].values.sum(axis=-1)
    np.testing.assert_allclose(sums, 0.0, atol=1e-6)


def test_locally_periodic_gp_annual_structure():
    """Correlation at 365-day lag should exceed correlation at 182-day lag."""
    T = 730
    doy = np.arange(T) % 365
    with pm.Model():
        gp = mean_zero_locally_periodic_gp("lp2", T=T, doy=doy)
        idata = pm.sample_prior_predictive(draws=500, random_seed=11)
    vals = idata.prior["lp2"].values.squeeze()  # (500, T)
    corr_365 = float(np.corrcoef(vals[:, 0], vals[:, 365])[0, 1])
    corr_182 = float(np.corrcoef(vals[:, 0], vals[:, 182])[0, 1])
    assert corr_365 > corr_182, (
        f"Annual correlation {corr_365:.3f} should exceed 6-month {corr_182:.3f}"
    )


def test_locally_periodic_gp_in_bounds_when_wrapped():
    """dynamic_parameter with locally-periodic GP stays in [lb, ub]."""
    T = 100
    doy = np.arange(T) % 365
    with pm.Model():
        theta = dynamic_parameter(
            "theta_lp", T=T, lb=0.5, ub=8.0,
            doy=doy, use_locally_periodic=True,
        )
        idata = pm.sample_prior_predictive(draws=100, random_seed=12)
    vals = idata.prior["theta_lp"].values
    assert (vals >= 0.5).all()
    assert (vals <= 8.0).all()

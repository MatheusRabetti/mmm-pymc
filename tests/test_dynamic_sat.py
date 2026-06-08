import numpy as np
import pymc as pm
import pytest
from model.direct import build_direct_effects

T = 40
C = 3
spend = np.random.default_rng(0).uniform(10_000, 200_000, size=(T, C))

def test_static_saturation_still_works():
    """Backward-compatible: dynamic_saturation=False (default) must still pass."""
    with pm.Model():
        effects = build_direct_effects(
            "d", raw_spend=spend,
            saturation_k_priors=[50_000] * C,
            roi_lb=[0.5] * C, roi_ub=[8.0] * C,
            peak_days=[3] * C, half_lives=[6] * C,
        )
        idata = pm.sample_prior_predictive(draws=20, random_seed=0)
    vals = idata.prior["d_total"].values
    assert vals.shape[-1] == T

def test_dynamic_saturation_shape():
    with pm.Model():
        effects = build_direct_effects(
            "d2", raw_spend=spend,
            saturation_k_priors=[50_000] * C,
            roi_lb=[0.5] * C, roi_ub=[8.0] * C,
            peak_days=[3] * C, half_lives=[6] * C,
            dynamic_saturation=True,
        )
        idata = pm.sample_prior_predictive(draws=20, random_seed=1)
    vals = idata.prior["d2_total"].values
    assert vals.shape[-1] == T

def test_dynamic_saturation_nonnegative():
    with pm.Model():
        effects = build_direct_effects(
            "d3", raw_spend=spend,
            saturation_k_priors=[50_000] * C,
            roi_lb=[0.5] * C, roi_ub=[8.0] * C,
            peak_days=[3] * C, half_lives=[6] * C,
            dynamic_saturation=True,
        )
        idata = pm.sample_prior_predictive(draws=50, random_seed=2)
    vals = idata.prior["d3_total"].values
    assert (vals >= 0).all()

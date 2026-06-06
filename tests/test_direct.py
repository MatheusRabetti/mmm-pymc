import numpy as np
import pymc as pm
import pytest
from model.direct import build_direct_effects

T = 40
C = 6  # generation channels
spend = np.random.default_rng(0).uniform(1_000, 200_000, size=(T, C))

def test_direct_effects_shape():
    with pm.Model():
        effects = build_direct_effects(
            name="direct",
            adstocked_spend=spend,
            saturation_k_priors=[50_000] * C,
            roi_lb=[0.5] * C,
            roi_ub=[10.0] * C,
        )
        idata = pm.sample_prior_predictive(draws=30, random_seed=0)
    vals = idata.prior["direct_total"].values
    assert vals.shape[-1] == T

def test_direct_effects_nonnegative():
    with pm.Model():
        effects = build_direct_effects(
            name="direct",
            adstocked_spend=spend,
            saturation_k_priors=[50_000] * C,
            roi_lb=[0.5] * C,
            roi_ub=[10.0] * C,
        )
        idata = pm.sample_prior_predictive(draws=100, random_seed=1)
    vals = idata.prior["direct_total"].values
    assert (vals >= 0).all()

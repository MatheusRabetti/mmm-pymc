import numpy as np
import pymc as pm
import pytest
from model.baseline import build_baseline

T = 40
t_idx = np.linspace(0, 1, T)
# Simulated macro: consumer_confidence and interest_rate, shape (T, 2)
macro = np.column_stack([
    np.linspace(85, 95, T),   # consumer_confidence
    np.linspace(4.0, 5.5, T), # interest_rate
])

def test_baseline_with_macro_shape():
    with pm.Model():
        bl = build_baseline("bl", T=T, lb=10.0, ub=5000.0,
                            t_index=t_idx, macro_series=macro)
        idata = pm.sample_prior_predictive(draws=50, random_seed=0)
    vals = idata.prior["bl"].values
    assert vals.shape[-1] == T

def test_baseline_with_macro_in_bounds():
    with pm.Model():
        bl = build_baseline("bl", T=T, lb=10.0, ub=5000.0,
                            t_index=t_idx, macro_series=macro)
        idata = pm.sample_prior_predictive(draws=100, random_seed=1)
    vals = idata.prior["bl"].values
    assert (vals >= 10.0).all()
    assert (vals <= 5000.0).all()

def test_baseline_without_macro_unchanged():
    """Calling without macro_series must still work (backward compatible)."""
    with pm.Model():
        bl = build_baseline("bl", T=T, lb=10.0, ub=5000.0)
        idata = pm.sample_prior_predictive(draws=30, random_seed=2)
    vals = idata.prior["bl"].values
    assert vals.shape[-1] == T

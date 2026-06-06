import numpy as np
import pymc as pm
import pytest
from model.baseline import build_baseline

T = 40

def test_baseline_shape():
    with pm.Model():
        bl = build_baseline("bl", T=T, lb=10.0, ub=5000.0)
        idata = pm.sample_prior_predictive(draws=50, random_seed=0)
    vals = idata.prior["bl"].values  # shape (1, 50, T)
    assert vals.shape[-1] == T

def test_baseline_in_bounds():
    with pm.Model():
        bl = build_baseline("bl", T=T, lb=10.0, ub=5000.0)
        idata = pm.sample_prior_predictive(draws=200, random_seed=1)
    vals = idata.prior["bl"].values
    assert (vals >= 10.0).all()
    assert (vals <= 5000.0).all()

def test_baseline_positive():
    with pm.Model():
        bl = build_baseline("bl", T=T, lb=1.0, ub=1000.0)
        idata = pm.sample_prior_predictive(draws=100, random_seed=2)
    vals = idata.prior["bl"].values
    assert (vals > 0).all()

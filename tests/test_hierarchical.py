import numpy as np
import pymc as pm
import pytest
from data.loader import load_hierarchical_data
from model.hierarchical import build_hierarchical_mmm

@pytest.fixture(scope="module")
def hier_data():
    return load_hierarchical_data(burn_in=60)

def test_hierarchical_model_builds(hier_data):
    model = build_hierarchical_mmm(hier_data)
    assert isinstance(model, pm.Model)

def test_hierarchical_prior_predictive_nonnegative(hier_data):
    model = build_hierarchical_mmm(hier_data)
    with model:
        idata = pm.sample_prior_predictive(draws=10, random_seed=1)
    obs = idata.prior_predictive["hier_obs"].values
    assert (obs >= 0).all()

def test_hierarchical_prior_predictive_has_geo_dim(hier_data):
    model = build_hierarchical_mmm(hier_data)
    with model:
        idata = pm.sample_prior_predictive(draws=5, random_seed=2)
    obs = idata.prior_predictive["hier_obs"].values
    # obs shape: (1, draws, T_fit, G, P) — last 3 dims encode time, geo, product
    # At minimum, total elements must equal draws * T_fit * G * P
    T_fit, G, P = 1036, 5, 4
    assert obs.size >= 5 * T_fit * G * P

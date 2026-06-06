import numpy as np
import pymc as pm
import pytest
from model.mmm import build_mmm
from data.loader import load_dataset

@pytest.fixture(scope="module")
def mmm_model_and_data():
    data = load_dataset()
    model, coords = build_mmm(data)
    return model, data, coords

def test_model_builds(mmm_model_and_data):
    model, data, coords = mmm_model_and_data
    assert isinstance(model, pm.Model)

def test_prior_predictive_runs(mmm_model_and_data):
    model, data, coords = mmm_model_and_data
    with model:
        idata = pm.sample_prior_predictive(draws=20, random_seed=0)
    assert "obs" in idata.prior_predictive

def test_prior_predictive_shape(mmm_model_and_data):
    model, data, coords = mmm_model_and_data
    with model:
        idata = pm.sample_prior_predictive(draws=20, random_seed=1)
    T_fit = 1096 - 60  # burn_in=60
    obs_vals = idata.prior_predictive["obs"].values
    assert obs_vals.shape[-1] == T_fit

def test_prior_predictive_nonnegative(mmm_model_and_data):
    model, data, coords = mmm_model_and_data
    with model:
        idata = pm.sample_prior_predictive(draws=50, random_seed=2)
    obs_vals = idata.prior_predictive["obs"].values
    assert (obs_vals >= 0).all()

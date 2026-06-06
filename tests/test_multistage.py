import numpy as np
import pymc as pm
import pytest
from model.multistage import build_funded_model
from data.loader import load_dataset

@pytest.fixture(scope="module")
def stage2_data():
    return load_dataset()

def test_funded_model_builds(stage2_data):
    model = build_funded_model(stage2_data, burn_in=60)
    assert isinstance(model, pm.Model)

def test_funded_prior_predictive(stage2_data):
    model = build_funded_model(stage2_data, burn_in=60)
    with model:
        idata = pm.sample_prior_predictive(draws=20, random_seed=0)
    assert "funded_obs" in idata.prior_predictive

def test_funded_predictions_le_created(stage2_data):
    model = build_funded_model(stage2_data, burn_in=60)
    with model:
        idata = pm.sample_prior_predictive(draws=50, random_seed=1)
    funded_pp = idata.prior_predictive["funded_obs"].values
    ac = stage2_data.account_creations.values[60:].astype(float)
    # Prior predictive mean should be plausible (within 1.5x of AC mean)
    assert funded_pp.mean() <= ac.mean() * 1.5

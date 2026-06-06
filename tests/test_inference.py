"""Smoke test: inference runner builds and prior predictive works."""
import numpy as np
import pymc as pm
import pytest
from model.inference import run_inference, InferenceConfig
from model.mmm import build_mmm
from data.loader import load_dataset

@pytest.fixture(scope="module")
def built_model():
    data = load_dataset()
    model, coords = build_mmm(data)
    return model, data

def test_inference_config_defaults():
    cfg = InferenceConfig()
    assert cfg.draws > 0
    assert cfg.tune > 0
    assert cfg.chains >= 2

def test_run_prior_predictive_only(built_model):
    model, data = built_model
    with model:
        idata = pm.sample_prior_predictive(draws=10, random_seed=42)
    assert "obs" in idata.prior_predictive

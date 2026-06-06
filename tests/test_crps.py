import numpy as np
import pytest
from evaluation.crps import compute_crps, scaled_crps_score

def test_crps_perfect_forecast():
    obs = np.array([100.0, 200.0, 150.0])
    samples = np.tile(obs, (500, 1)).T  # (3, 500)
    crps = compute_crps(obs, samples)
    np.testing.assert_allclose(crps, 0.0, atol=0.1)

def test_crps_positive():
    rng = np.random.default_rng(0)
    obs = rng.poisson(200, size=50).astype(float)
    samples = rng.poisson(200, size=(50, 500)).astype(float)
    crps = compute_crps(obs, samples)
    assert (crps >= 0).all()

def test_scaled_crps_between_zero_and_one():
    rng = np.random.default_rng(1)
    obs = rng.poisson(500, size=100).astype(float)
    samples = rng.poisson(500, size=(100, 500)).astype(float)
    score = scaled_crps_score(obs, samples)
    assert 0.0 <= score <= 1.0

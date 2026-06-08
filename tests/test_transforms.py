import numpy as np
import pytest
from model.transforms import negbin_adstock_weights, apply_adstock, make_adstock_toeplitz, adstock_pytensor
import pytensor.tensor as pt

def test_weights_sum_to_one():
    w = negbin_adstock_weights(peak_day=7, half_life=14)
    assert abs(w.sum() - 1.0) < 1e-6

def test_weights_nonnegative():
    w = negbin_adstock_weights(peak_day=3, half_life=6)
    assert (w >= 0).all()

def test_peak_day_zero_is_impulse():
    w = negbin_adstock_weights(peak_day=0, half_life=1)
    assert w[0] == pytest.approx(1.0)
    assert w[1:].sum() == pytest.approx(0.0)

def test_apply_adstock_shape():
    spend = np.ones(50)
    out = apply_adstock(spend, peak_day=3, half_life=6)
    assert out.shape == (50,)

def test_apply_adstock_zero_input():
    spend = np.zeros(50)
    out = apply_adstock(spend, peak_day=7, half_life=14)
    assert (out == 0).all()

def test_apply_adstock_steady_state():
    # Constant spend → adstocked should converge to spend (weights sum to 1)
    spend = np.ones(200) * 1000.0
    out = apply_adstock(spend, peak_day=7, half_life=14)
    assert abs(out[-1] - 1000.0) < 1.0


def test_toeplitz_shape():
    T = 30
    w = negbin_adstock_weights(peak_day=3, half_life=6)
    W = make_adstock_toeplitz(T, w)
    assert W.shape == (T, T)


def test_toeplitz_lower_triangular():
    T = 20
    w = negbin_adstock_weights(peak_day=2, half_life=4)
    W = make_adstock_toeplitz(T, w)
    assert (W[np.triu_indices(T, k=1)] == 0).all()


def test_toeplitz_matches_fft_adstock():
    """Toeplitz matrix multiply must equal FFT-based apply_adstock."""
    T = 50
    spend = np.random.default_rng(0).uniform(1_000, 100_000, T)
    w = negbin_adstock_weights(peak_day=5, half_life=10)
    W = make_adstock_toeplitz(T, w)
    fft_result = apply_adstock(spend, peak_day=5, half_life=10)
    toeplitz_result = W @ spend
    np.testing.assert_allclose(fft_result, toeplitz_result, atol=1e-8)


def test_adstock_pytensor_output():
    T = 40
    spend = np.random.default_rng(1).uniform(1_000, 50_000, T)
    w = negbin_adstock_weights(peak_day=3, half_life=6)
    W = make_adstock_toeplitz(T, w)
    effect_tensor = pt.as_tensor_variable(spend.astype('float64'))
    result = adstock_pytensor(effect_tensor, W).eval()
    expected = apply_adstock(spend, peak_day=3, half_life=6)
    np.testing.assert_allclose(result, expected, atol=1e-8)

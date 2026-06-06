import numpy as np
import pytest
from model.transforms import negbin_adstock_weights, apply_adstock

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

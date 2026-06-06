import numpy as np
import pytensor.tensor as pt
import pytest
from model.saturation import hill, hill_np

def test_hill_np_half_saturation():
    assert hill_np(100_000, k=100_000) == pytest.approx(0.5)

def test_hill_np_zero_spend():
    assert hill_np(0.0, k=50_000) == pytest.approx(0.0)

def test_hill_np_high_spend():
    assert hill_np(1e9, k=50_000) == pytest.approx(1.0, abs=1e-4)

def test_hill_np_monotone():
    spends = np.linspace(0, 500_000, 100)
    vals = np.array([hill_np(s, k=100_000) for s in spends])
    assert (np.diff(vals) >= 0).all()

def test_hill_pytensor_shape():
    x = pt.vector("x")
    k = pt.scalar("k")
    out = hill(x, k)
    assert out.ndim == 1

def test_hill_pytensor_values():
    x_val = np.array([0.0, 50_000.0, 100_000.0])
    x_sym = pt.as_tensor_variable(x_val)
    result = hill(x_sym, k=100_000.0).eval()
    np.testing.assert_allclose(result, [0.0, 1/3, 0.5], atol=1e-6)

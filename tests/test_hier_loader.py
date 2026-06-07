import numpy as np
import pytest
from data.loader import load_hierarchical_data, HierarchicalMMMData

def test_hier_data_returns_dataclass():
    data = load_hierarchical_data(burn_in=60)
    assert isinstance(data, HierarchicalMMMData)

def test_hier_spend_shape():
    data = load_hierarchical_data(burn_in=60)
    T_fit = 1096 - 60
    assert data.spend_gp.shape == (T_fit, 5, 4, 9)

def test_hier_ac_shape():
    data = load_hierarchical_data(burn_in=60)
    T_fit = 1096 - 60
    assert data.ac_gp.shape == (T_fit, 5, 4)

def test_hier_no_negatives():
    data = load_hierarchical_data(burn_in=60)
    assert (data.spend_gp >= 0).all()
    assert (data.ac_gp >= 0).all()

def test_hier_national_totals_match():
    """Sum of geo×product spend should equal national spend."""
    from data.loader import load_dataset
    data_nat = load_dataset()
    data_hier = load_hierarchical_data(burn_in=60)
    nat_spend = data_nat.spend.values[60:]   # (T_fit, 9)
    hier_sum = data_hier.spend_gp.sum(axis=(1, 2))  # (T_fit, 9)
    np.testing.assert_allclose(nat_spend, hier_sum, atol=1e-3)

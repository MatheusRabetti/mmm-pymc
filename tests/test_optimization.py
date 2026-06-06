import numpy as np
import pytest
from optimization.marginal_roi import compute_marginal_roi
from optimization.budget import optimize_budget

def test_marginal_roi_decreasing():
    spends = np.array([10_000, 50_000, 100_000, 200_000, 500_000], dtype=float)
    mroi = compute_marginal_roi(spends, k=100_000, roi_mean=3.0, hill_slope=1.0)
    assert (np.diff(mroi) < 0).all()

def test_marginal_roi_nonnegative():
    spends = np.linspace(0, 500_000, 50)
    mroi = compute_marginal_roi(spends, k=100_000, roi_mean=3.0)
    assert (mroi >= 0).all()

def test_budget_optimizer_returns_valid_allocation():
    budget = 500_000.0
    channels = ["TV", "YouTube", "Meta Prospecting"]
    k_values = [250_000.0, 100_000.0, 50_000.0]
    roi_means = [3.5, 2.8, 2.0]
    result = optimize_budget(budget, channels, k_values, roi_means)
    assert set(result.keys()) == set(channels)
    assert abs(sum(result.values()) - budget) < 1.0

def test_budget_optimizer_respects_bounds():
    budget = 300_000.0
    channels = ["TV", "YouTube"]
    k_values = [250_000.0, 100_000.0]
    roi_means = [3.5, 2.8]
    min_bounds = {"TV": 50_000.0, "YouTube": 30_000.0}
    result = optimize_budget(budget, channels, k_values, roi_means, min_bounds=min_bounds)
    for ch, min_s in min_bounds.items():
        assert result[ch] >= min_s - 1.0

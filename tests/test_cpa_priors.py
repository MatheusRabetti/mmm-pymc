import pytest
from model.priors import CHANNEL_PRIORS, CPA_PRIORS

def test_cpa_priors_all_channels():
    for ch in CHANNEL_PRIORS:
        assert ch in CPA_PRIORS, f"Missing CPA prior for {ch}"

def test_cpa_bounds_ordered():
    for ch, p in CPA_PRIORS.items():
        assert p["cpa_lb"] < p["cpa_ub"], f"{ch}: cpa_lb >= cpa_ub"

def test_cpa_positive():
    for ch, p in CPA_PRIORS.items():
        assert p["cpa_lb"] > 0, f"{ch}: cpa_lb must be positive"

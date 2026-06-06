import numpy as np
import pytest
from evaluation.stability import compute_interval_overlap, compute_stability_report

rng = np.random.default_rng(0)
samples_w1 = rng.normal(loc=2.0, scale=0.5, size=2000)
samples_w2 = rng.normal(loc=2.1, scale=0.5, size=2000)

def test_overlap_same_distribution():
    overlap = compute_interval_overlap(samples_w1, samples_w1, hdi_prob=0.5)
    assert overlap == pytest.approx(1.0, abs=0.05)

def test_overlap_between_zero_and_one():
    overlap = compute_interval_overlap(samples_w1, samples_w2, hdi_prob=0.5)
    assert 0.0 <= overlap <= 1.0

def test_stability_report_structure():
    channels = {"TV": (samples_w1, samples_w2), "YouTube": (samples_w1, samples_w1)}
    report = compute_stability_report(channels)
    assert "TV" in report
    assert "mean_overlap" in report["TV"]
    assert 0.0 <= report["TV"]["mean_overlap"] <= 1.0

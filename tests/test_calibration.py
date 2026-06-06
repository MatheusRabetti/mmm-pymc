import pandas as pd
import pytest
from calibration.experiments import ExperimentCalibration, build_experiment_priors

EXPERIMENTS = pd.DataFrame([
    {"experiment_id": "META_GEO_2023_05",  "channel": "Meta Prospecting",
     "start_date": "2023-05-01", "end_date": "2023-05-28",
     "lift_estimate": 1.8, "standard_error": 0.3, "experiment_type": "Geo Experiment"},
])

def test_calibration_parses_experiments():
    cal = ExperimentCalibration(EXPERIMENTS)
    assert len(cal.experiments) == 1

def test_build_experiment_priors_returns_dict():
    dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    cal = ExperimentCalibration(EXPERIMENTS)
    priors = cal.build_priors(dates, burn_in=60)
    assert "Meta Prospecting" in priors

def test_experiment_prior_has_required_keys():
    dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    cal = ExperimentCalibration(EXPERIMENTS)
    priors = cal.build_priors(dates, burn_in=60)
    meta_prior = priors["Meta Prospecting"]
    assert hasattr(meta_prior, "roi_mu")
    assert hasattr(meta_prior, "roi_sigma")
    assert hasattr(meta_prior, "window_mask")

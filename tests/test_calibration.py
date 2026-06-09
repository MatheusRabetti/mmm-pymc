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

def test_build_experiment_priors_returns_list():
    dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    cal = ExperimentCalibration(EXPERIMENTS)
    priors = cal.build_priors(dates, burn_in=60)
    assert len(priors) == 1
    assert priors[0].channel == "Meta Prospecting"

def test_experiment_prior_has_required_keys():
    dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    cal = ExperimentCalibration(EXPERIMENTS)
    priors = cal.build_priors(dates, burn_in=60)
    meta_prior = priors[0]
    assert hasattr(meta_prior, "roi_mu")
    assert hasattr(meta_prior, "roi_sigma")
    assert hasattr(meta_prior, "window_mask")


def test_two_experiments_same_channel():
    """Both experiments for the same channel must appear in the output."""
    experiments = pd.DataFrame([
        {"experiment_id": "META_2023_05", "channel": "Meta Prospecting",
         "start_date": "2023-05-01", "end_date": "2023-05-28",
         "lift_estimate": 1.8, "standard_error": 0.3, "experiment_type": "Geo"},
        {"experiment_id": "META_2024_02", "channel": "Meta Prospecting",
         "start_date": "2024-02-01", "end_date": "2024-02-28",
         "lift_estimate": 2.1, "standard_error": 0.4, "experiment_type": "Holdout"},
    ])
    dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    cal = ExperimentCalibration(experiments)
    priors = cal.build_priors(dates, burn_in=60)
    assert len(priors) == 2
    channels = [p.channel for p in priors]
    assert channels.count("Meta Prospecting") == 2

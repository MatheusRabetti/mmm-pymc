import numpy as np
import pytest
from dashboard.io import load_data, make_mock_posterior, MockPosterior

def test_load_data_returns_mmm_data():
    from data.loader import MMMData
    data = load_data()
    assert isinstance(data, MMMData)
    assert len(data.dates) == 1096

def test_mock_posterior_shapes():
    mock = make_mock_posterior(n_samples=20, T_fit=100)
    assert mock.baseline.shape == (20, 100)
    assert mock.channel_beta.shape[0] == 20
    assert mock.channel_k.shape[0] == 20
    assert mock.mu.shape[0] == 20

def test_mock_posterior_nonnegative():
    mock = make_mock_posterior(n_samples=20, T_fit=100)
    assert (mock.mu >= 0).all()
    assert (mock.baseline >= 0).all()

def test_prepare_contribution_data():
    from dashboard.tab_current import prepare_contribution_data
    mock = make_mock_posterior(n_samples=20, T_fit=100)
    df = prepare_contribution_data(mock, n_days=50)
    assert "channel" in df.columns
    assert "contribution" in df.columns
    assert (df["contribution"] >= 0).all()

def test_prepare_saturation_curve():
    from dashboard.tab_channels import prepare_saturation_curve
    mock = make_mock_posterior(n_samples=20, T_fit=100)
    df = prepare_saturation_curve(mock, channel="TV")
    assert "spend" in df.columns
    assert "effect_mean" in df.columns
    assert (df["effect_mean"] >= 0).all()
    # Monotone: effect increases with spend
    assert (df["effect_mean"].diff().dropna() >= -0.001).all()

def test_prepare_indirect_waterfall():
    from dashboard.tab_indirect import prepare_indirect_waterfall
    mock = make_mock_posterior(n_samples=20, T_fit=100)
    df = prepare_indirect_waterfall(mock)
    assert "link" in df.columns
    assert "alpha" in df.columns
    assert len(df) > 0

def test_prepare_forecast_scenarios():
    from dashboard.tab_forecast import prepare_scenario_forecast
    mock = make_mock_posterior(n_samples=30, T_fit=100)
    result = prepare_scenario_forecast(mock, horizon=30)
    assert result["mean"].shape == (30,)
    assert (result["mean"] >= 0).all()

def test_prepare_eval_metrics():
    from dashboard.tab_eval import prepare_eval_summary
    mock = make_mock_posterior(n_samples=20, T_fit=200)
    summary = prepare_eval_summary(mock, holdout_days=60)
    assert "crps_score" in summary
    assert "mae" in summary
    assert "coverage_50" in summary
    assert 0.0 <= summary["coverage_50"] <= 1.0

# ── Multi-stage tab ───────────────────────────────────────────────────

def test_mock_posterior_has_funded_fields():
    mock = make_mock_posterior(n_samples=20, T_fit=100)
    assert hasattr(mock, "funded_obs")
    assert hasattr(mock, "mu_funded")
    assert hasattr(mock, "funding_rate_df")
    assert mock.funded_obs.shape == mock.obs.shape
    assert mock.mu_funded.shape == (20, mock.obs.shape[0])

def test_funded_obs_le_ac():
    mock = make_mock_posterior(n_samples=20, T_fit=100)
    assert (mock.funded_obs <= mock.obs).all()

def test_mu_funded_nonnegative():
    mock = make_mock_posterior(n_samples=20, T_fit=100)
    assert (mock.mu_funded >= 0).all()

def test_prepare_funding_by_channel():
    from dashboard.tab_multistage import prepare_funding_by_channel
    mock = make_mock_posterior(n_samples=10, T_fit=50)
    df = prepare_funding_by_channel(mock.funding_rate_df)
    assert "channel" in df.columns
    assert "funding_rate" in df.columns
    assert "median_days_to_fund" in df.columns
    assert (df["funding_rate"] > 0).all()
    assert (df["median_days_to_fund"] > 0).all()

# ── Geo tab ───────────────────────────────────────────────────────────

def test_prepare_ac_by_geo():
    from dashboard.tab_geo import prepare_ac_by_geo
    from data.loader import load_hierarchical_data
    hier = load_hierarchical_data(burn_in=60)
    df = prepare_ac_by_geo(hier.ac_gp, hier.dates)
    assert "geo" in df.columns
    assert "account_creations" in df.columns
    assert set(df["geo"].unique()) == set(["California", "Texas", "Florida", "New York", "Illinois"])
    assert (df["account_creations"] >= 0).all()

def test_prepare_metrics_table():
    from dashboard.tab_geo import prepare_metrics_table
    from data.loader import load_hierarchical_data
    hier = load_hierarchical_data(burn_in=60)
    df = prepare_metrics_table(hier.ac_gp, hier.spend_gp)
    assert len(df) == 5
    assert "Geography" in df.columns
    assert "Total Signups" in df.columns

def test_prepare_lift_calibration_comparison():
    from dashboard.tab_lift import prepare_calibration_comparison, prepare_experiment_table
    from data.loader import load_dataset
    data = load_dataset()
    mock = make_mock_posterior(n_samples=20, T_fit=1036)
    fit_dates = data.dates[60:][:mock.channel_beta.shape[2]]
    comp = prepare_calibration_comparison(mock, data.experiments, fit_dates)
    assert len(comp) >= 1
    for col in ["lift", "se", "post_med", "post_lo", "post_hi", "uncertainty_reduction", "agree"]:
        assert col in comp.columns
    assert (comp["post_hi"] >= comp["post_lo"]).all()
    reg = prepare_experiment_table(data.experiments)
    assert "Experiment" in reg.columns and len(reg) == len(data.experiments)


def test_prepare_actionable_insights():
    from dashboard.tab_current import prepare_actionable_insights
    mock = make_mock_posterior(n_samples=20, T_fit=100)
    ins = prepare_actionable_insights(mock)
    assert ins["invest"] in mock.channel_names
    assert ins["best_roi"] in mock.channel_names
    df = ins["table"]
    assert "Marginal signups per $1k" in df.columns
    assert "Saturation" in df.columns
    assert len(df) == len(mock.channel_names)

def test_prepare_survival_curve():
    from dashboard.tab_multistage import prepare_survival_curve
    mock = make_mock_posterior(n_samples=10, T_fit=50)
    curve = prepare_survival_curve(mock.funding_rate_df, "TV", max_days=90)
    assert "day" in curve.columns and "pct_funded" in curve.columns
    # Cumulative → monotonically non-decreasing, starts near 0
    assert (curve["pct_funded"].diff().dropna() >= -1e-9).all()
    assert curve["pct_funded"].iloc[0] < curve["pct_funded"].iloc[-1]

def test_brand_search_dollar_waterfall():
    from dashboard.tab_indirect import prepare_dollar_waterfall
    from data.loader import load_dataset
    data = load_dataset()
    mock = make_mock_posterior(n_samples=10, T_fit=100)
    df = prepare_dollar_waterfall(mock, data, capture_channel="Brand Search")
    assert "component" in df.columns
    assert "daily_spend_usd" in df.columns
    assert len(df) >= 2
    assert (df["daily_spend_usd"] >= 0).all()

# ── Trained-model adapter ──────────────────────────────────────────────

import os
import pytest

_TRAINED = os.path.exists("inference_results.nc")

@pytest.mark.skipif(not _TRAINED, reason="no trained inference_results.nc present")
def test_inference_to_posterior_shapes():
    """The adapter must produce a MockPosterior the tabs can consume."""
    import arviz as az
    from dashboard.io import inference_to_posterior, load_data, MockPosterior
    idata = az.from_netcdf("inference_results.nc")
    data = load_data()
    post = inference_to_posterior(idata, data)
    assert isinstance(post, MockPosterior)
    S = post.mu.shape[0]
    T_fit = post.mu.shape[1]
    assert post.channel_beta.shape == (S, 9, T_fit)
    assert post.channel_k.shape == (S, 9)
    assert post.channel_effect.shape == (S, 9, T_fit)
    assert post.obs.shape == (T_fit,)
    assert post.funded_obs.shape == (T_fit,)
    assert (post.mu >= 0).all()
    assert len(post.indirect_alpha) > 0

@pytest.mark.skipif(not _TRAINED, reason="no trained inference_results.nc present")
def test_trained_posterior_feeds_all_tabs():
    """Every tab's data-prep function must accept the trained posterior."""
    import arviz as az
    from dashboard.io import inference_to_posterior, load_data
    from dashboard.tab_current import prepare_contribution_data
    from dashboard.tab_channels import prepare_saturation_curve
    from dashboard.tab_indirect import prepare_indirect_waterfall, prepare_dollar_waterfall
    from dashboard.tab_forecast import prepare_scenario_forecast
    from dashboard.tab_eval import prepare_eval_summary
    from dashboard.tab_multistage import prepare_funding_by_channel

    idata = az.from_netcdf("inference_results.nc")
    data = load_data()
    post = inference_to_posterior(idata, data)

    assert (prepare_contribution_data(post, n_days=90)["contribution"] >= 0).all()
    assert (prepare_saturation_curve(post, channel="TV")["effect_mean"] >= 0).all()
    assert len(prepare_indirect_waterfall(post)) > 0
    assert (prepare_dollar_waterfall(post, data, capture_channel="Brand Search")["daily_spend_usd"] >= 0).all()
    assert prepare_scenario_forecast(post, horizon=30)["mean"].shape == (30,)
    assert 0.0 <= prepare_eval_summary(post, holdout_days=60)["coverage_50"] <= 1.0
    assert (prepare_funding_by_channel(post.funding_rate_df)["funding_rate"] > 0).all()

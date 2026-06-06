import numpy as np
import pytest
from forecasting.engine import ScenarioForecaster, ForecastResult

rng = np.random.default_rng(0)
N_SAMPLES = 100
T_FUTURE = 30
N_CHANNELS = 9

posterior_beta = rng.uniform(0.5, 5.0, (N_SAMPLES, N_CHANNELS, T_FUTURE))
baseline_samples = rng.uniform(100, 500, (N_SAMPLES, T_FUTURE))
k_samples = rng.uniform(10_000, 200_000, (N_SAMPLES, N_CHANNELS))

def test_forecast_returns_result():
    future_spend = rng.uniform(5_000, 50_000, (T_FUTURE, N_CHANNELS))
    forecaster = ScenarioForecaster(
        posterior_beta=posterior_beta,
        baseline_samples=baseline_samples,
        k_samples=k_samples,
    )
    result = forecaster.forecast(future_spend)
    assert isinstance(result, ForecastResult)

def test_forecast_shape():
    future_spend = rng.uniform(5_000, 50_000, (T_FUTURE, N_CHANNELS))
    forecaster = ScenarioForecaster(
        posterior_beta=posterior_beta,
        baseline_samples=baseline_samples,
        k_samples=k_samples,
    )
    result = forecaster.forecast(future_spend)
    assert result.mean.shape == (T_FUTURE,)
    assert result.hdi_50.shape == (T_FUTURE, 2)

def test_forecast_nonnegative():
    future_spend = rng.uniform(5_000, 50_000, (T_FUTURE, N_CHANNELS))
    forecaster = ScenarioForecaster(
        posterior_beta=posterior_beta,
        baseline_samples=baseline_samples,
        k_samples=k_samples,
    )
    result = forecaster.forecast(future_spend)
    assert (result.mean >= 0).all()

import numpy as np
import pytest
from evaluation.backtest import rolling_origin_backtest, BacktestResult

rng = np.random.default_rng(42)
T_fit = 400
observations = rng.poisson(500, T_fit).astype(float)

def _mock_forecast_fn(train_end: int, horizon: int) -> np.ndarray:
    """Returns (horizon, S=100) mock posterior predictive."""
    rng_f = np.random.default_rng(train_end)
    return rng_f.poisson(500, (horizon, 100)).astype(float)

def test_backtest_returns_result():
    result = rolling_origin_backtest(
        observations=observations,
        forecast_fn=_mock_forecast_fn,
        min_train=200,
        horizon=60,
        step=60,
    )
    assert isinstance(result, BacktestResult)

def test_backtest_has_correct_number_of_windows():
    result = rolling_origin_backtest(
        observations=observations,
        forecast_fn=_mock_forecast_fn,
        min_train=200,
        horizon=60,
        step=60,
    )
    # Windows at train_end = 200, 260, 320 (step=60, T_fit-horizon=340)
    assert len(result.windows) == 3

def test_backtest_crps_in_range():
    result = rolling_origin_backtest(
        observations=observations,
        forecast_fn=_mock_forecast_fn,
        min_train=200,
        horizon=60,
        step=60,
    )
    assert 0.0 <= result.mean_crps <= 1.0

def test_backtest_coverage_in_range():
    result = rolling_origin_backtest(
        observations=observations,
        forecast_fn=_mock_forecast_fn,
        min_train=200,
        horizon=60,
        step=60,
    )
    for cov in result.coverage_50:
        assert 0.0 <= cov <= 1.0

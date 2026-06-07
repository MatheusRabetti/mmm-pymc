"""
Rolling origin backtesting.

Spec §19: Assess forecast accuracy across rolling train/holdout windows.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from evaluation.holdout import HoldoutEvaluator


@dataclass
class BacktestWindow:
    train_end: int   # index into T_fit series
    holdout_n: int   # number of held-out days


@dataclass
class BacktestResult:
    windows: list[BacktestWindow]
    crps_scores: list[float]
    mae_scores: list[float]
    coverage_50: list[float]
    coverage_95: list[float]

    @property
    def mean_crps(self) -> float:
        return float(np.mean(self.crps_scores))

    @property
    def mean_mae(self) -> float:
        return float(np.mean(self.mae_scores))

    @property
    def mean_coverage_50(self) -> float:
        return float(np.mean(self.coverage_50))

    @property
    def mean_coverage_95(self) -> float:
        return float(np.mean(self.coverage_95))


def rolling_origin_backtest(
    observations: np.ndarray,
    forecast_fn,
    min_train: int = 365,
    horizon: int = 90,
    step: int = 90,
) -> BacktestResult:
    """
    Rolling origin backtest.

    For each origin (train_end), call forecast_fn(train_end, horizon) to get
    posterior predictive samples for the holdout window, then evaluate.

    Args:
        observations: (T_fit,) observed series post burn-in
        forecast_fn: callable(train_end: int, horizon: int) -> (horizon, S) pp_samples
        min_train: minimum number of training days before first holdout
        horizon: number of days in each holdout window
        step: number of days between each origin

    Returns:
        BacktestResult with per-window and aggregate metrics
    """
    T = len(observations)
    windows: list[BacktestWindow] = []
    crps_scores, mae_scores, cov_50, cov_95 = [], [], [], []

    for train_end in range(min_train, T - horizon + 1, step):
        window = BacktestWindow(train_end=train_end, holdout_n=horizon)
        windows.append(window)

        pp_samples = forecast_fn(train_end, horizon)  # (horizon, S)
        obs_ho = observations[train_end: train_end + horizon]

        evaluator = HoldoutEvaluator(holdout_start=0)
        result = evaluator.evaluate(obs_ho, pp_samples)

        crps_scores.append(result["crps_score"])
        mae_scores.append(result["mae"])
        cov_50.append(result["coverage_50"])
        cov_95.append(result["coverage_95"])

    return BacktestResult(
        windows=windows,
        crps_scores=crps_scores,
        mae_scores=mae_scores,
        coverage_50=cov_50,
        coverage_95=cov_95,
    )

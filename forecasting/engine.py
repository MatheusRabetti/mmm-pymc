"""
Scenario forecasting engine.

Given posterior samples of model parameters and a future spend plan,
propagate uncertainty to produce predictive distributions.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass


@dataclass
class ForecastResult:
    mean: np.ndarray        # (T_future,) posterior predictive mean
    hdi_50: np.ndarray      # (T_future, 2) 50% HDI
    hdi_95: np.ndarray      # (T_future, 2) 95% HDI
    total_mean: float
    total_hdi_95: tuple[float, float]


class ScenarioForecaster:
    def __init__(
        self,
        posterior_beta: np.ndarray,   # (S, C, T_future) — time-varying ROI samples
        baseline_samples: np.ndarray, # (S, T_future) — baseline samples
        k_samples: np.ndarray,        # (S, C) — saturation k samples
    ):
        self.posterior_beta = posterior_beta
        self.baseline_samples = baseline_samples
        self.k_samples = k_samples
        self.S, self.C, _ = posterior_beta.shape

    def forecast(self, future_spend: np.ndarray) -> ForecastResult:
        """
        Forecast account creations for a given spend plan.

        Args:
            future_spend: (T_future, C) spend plan

        Returns ForecastResult with posterior predictive distribution.
        """
        T_future, C = future_spend.shape
        assert C == self.C

        all_forecasts = np.zeros((self.S, T_future))
        for s in range(self.S):
            baseline = self.baseline_samples[s, :T_future]
            channel_total = np.zeros(T_future)
            for c in range(C):
                spend_c = future_spend[:, c]
                k_c = self.k_samples[s, c]
                beta_c = self.posterior_beta[s, c, :T_future]
                sat = spend_c / (spend_c + k_c)
                channel_total += beta_c * sat
            all_forecasts[s] = baseline + channel_total

        all_forecasts = np.maximum(all_forecasts, 0.0)
        mean = all_forecasts.mean(axis=0)
        hdi_50 = np.stack([np.percentile(all_forecasts, 25, axis=0),
                           np.percentile(all_forecasts, 75, axis=0)], axis=1)
        hdi_95 = np.stack([np.percentile(all_forecasts, 2.5, axis=0),
                           np.percentile(all_forecasts, 97.5, axis=0)], axis=1)

        totals = all_forecasts.sum(axis=1)
        total_hdi = (float(np.percentile(totals, 2.5)), float(np.percentile(totals, 97.5)))

        return ForecastResult(
            mean=mean,
            hdi_50=hdi_50,
            hdi_95=hdi_95,
            total_mean=float(totals.mean()),
            total_hdi_95=total_hdi,
        )

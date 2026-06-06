"""
Experiment calibration module.

Each experiment provides an estimate of ROI (lift_estimate ± standard_error).
We inject this as a Gaussian prior on the channel's mean ROI during the experiment window.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class ExperimentPrior:
    channel: str
    roi_mu: float
    roi_sigma: float
    window_mask: np.ndarray  # bool (T_fit,) — True during experiment window (post burn-in)
    experiment_id: str
    mode: str = "gaussian"


class ExperimentCalibration:
    def __init__(self, experiments_df: pd.DataFrame):
        self.experiments = experiments_df.copy()
        self.experiments["start_date"] = pd.to_datetime(self.experiments["start_date"])
        self.experiments["end_date"]   = pd.to_datetime(self.experiments["end_date"])

    def build_priors(self, dates: pd.DatetimeIndex, burn_in: int = 60) -> dict[str, ExperimentPrior]:
        """
        Build experiment priors for each channel that has an experiment.

        Returns dict: channel_name → ExperimentPrior
        """
        fit_dates = dates[burn_in:]
        priors: dict[str, ExperimentPrior] = {}

        for _, row in self.experiments.iterrows():
            mask = (fit_dates >= row["start_date"]) & (fit_dates <= row["end_date"])
            if not mask.any():
                continue

            roi_mu    = float(row["lift_estimate"])
            roi_sigma = float(row["standard_error"])

            priors[row["channel"]] = ExperimentPrior(
                channel=row["channel"],
                roi_mu=roi_mu,
                roi_sigma=roi_sigma,
                window_mask=np.asarray(mask),
                experiment_id=row["experiment_id"],
            )

        return priors


def build_experiment_priors(
    experiments_df: pd.DataFrame,
    dates: pd.DatetimeIndex,
    burn_in: int = 60,
) -> dict[str, ExperimentPrior]:
    """Convenience wrapper around ExperimentCalibration."""
    return ExperimentCalibration(experiments_df).build_priors(dates, burn_in)

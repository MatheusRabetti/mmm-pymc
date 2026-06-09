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

    def build_priors(self, dates: pd.DatetimeIndex, burn_in: int = 60) -> list[ExperimentPrior]:
        """Build one ExperimentPrior per experiment row (supports multiple per channel)."""
        fit_dates = dates[burn_in:]
        priors: list[ExperimentPrior] = []

        for _, row in self.experiments.iterrows():
            mask = (fit_dates >= row["start_date"]) & (fit_dates <= row["end_date"])
            if not mask.any():
                continue

            priors.append(ExperimentPrior(
                channel=row["channel"],
                roi_mu=float(row["lift_estimate"]),
                roi_sigma=float(row["standard_error"]),
                window_mask=np.asarray(mask),
                experiment_id=row["experiment_id"],
            ))

        return priors


def build_experiment_priors(
    experiments_df: pd.DataFrame,
    dates: pd.DatetimeIndex,
    burn_in: int = 60,
) -> list[ExperimentPrior]:
    """Convenience wrapper around ExperimentCalibration."""
    return ExperimentCalibration(experiments_df).build_priors(dates, burn_in)

"""Holdout forecast evaluation."""

from __future__ import annotations
import numpy as np
from evaluation.crps import compute_crps, scaled_crps_score
from dataclasses import dataclass


@dataclass
class HoldoutEvaluator:
    holdout_start: int

    def evaluate(self, observations: np.ndarray, pp_samples: np.ndarray) -> dict:
        """
        Evaluate posterior predictive against held-out observations.

        Args:
            observations: (T_fit,) full observed series (post burn-in)
            pp_samples: (T_fit, S) posterior predictive samples

        Returns:
            dict with evaluation metrics on the holdout period only.
        """
        obs_ho  = observations[self.holdout_start:]
        pp_ho   = pp_samples[self.holdout_start:, :]
        T_ho, S = pp_ho.shape

        crps_score = scaled_crps_score(obs_ho, pp_ho)

        median_pred = np.median(pp_ho, axis=1)
        mae = float(np.abs(obs_ho - median_pred).mean())

        lo_50, hi_50 = np.percentile(pp_ho, [25, 75], axis=1)
        lo_95, hi_95 = np.percentile(pp_ho, [2.5, 97.5], axis=1)
        coverage_50 = float(((obs_ho >= lo_50) & (obs_ho <= hi_50)).mean())
        coverage_95 = float(((obs_ho >= lo_95) & (obs_ho <= hi_95)).mean())

        return {
            "crps_score": crps_score,
            "mae": mae,
            "coverage_50": coverage_50,
            "coverage_95": coverage_95,
            "n_holdout": T_ho,
        }

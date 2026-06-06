"""
Marginal ROI computation from Hill saturation curves.

marginal_ROI(spend) = d/d(spend) [roi * hill(spend, k)]
For Hill slope = 1: marginal_ROI = roi * k / (spend + k)^2
"""

from __future__ import annotations
import numpy as np


def compute_marginal_roi(
    spends: np.ndarray,
    k: float,
    roi_mean: float,
    hill_slope: float = 1.0,
) -> np.ndarray:
    """Compute marginal ROI at each spend level."""
    if hill_slope == 1.0:
        return roi_mean * k / (spends + k) ** 2
    hs = hill_slope
    return roi_mean * hs * k**hs * spends**(hs - 1) / (k**hs + spends**hs)**2


def total_effect(spend: float, k: float, roi_mean: float) -> float:
    """Total effect at a given spend level."""
    return roi_mean * spend / (spend + k)

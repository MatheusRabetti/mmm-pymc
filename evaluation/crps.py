"""
Continuous Ranked Probability Score (CRPS) for evaluating MMM forecasts.

Primary metric: `1 - scaled_CRPS`.

CRPS formula (energy score decomposition):
  CRPS(F, y) = E_F[|X - y|] - 0.5 * E_F[|X - X'|]
"""

from __future__ import annotations
import numpy as np


def compute_crps(observations: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """
    Compute CRPS for each observation.

    Args:
        observations: (T,) observed values
        samples: (T, S) posterior predictive samples

    Returns:
        (T,) CRPS values — lower is better, 0 is perfect.
    """
    T, S = samples.shape
    assert len(observations) == T

    term1 = np.abs(samples - observations[:, None]).mean(axis=1)

    if S > 1000:
        idx = np.random.choice(S, 500, replace=False)
        s_sub = samples[:, idx]
    else:
        s_sub = samples
    n_sub = s_sub.shape[1]
    diff_mat = np.abs(s_sub[:, :, None] - s_sub[:, None, :])  # (T, n, n)
    term2 = diff_mat.mean(axis=(1, 2)) * 0.5

    return term1 - term2


def scaled_crps_score(
    observations: np.ndarray,
    samples: np.ndarray,
    scale_by: str = "mean",
) -> float:
    """
    Compute `1 - scaled_CRPS`.

    Returns a score in [0, 1] where 1 is perfect.
    """
    crps = compute_crps(observations, samples)
    if scale_by == "mean":
        scale = observations.mean()
    elif scale_by == "std":
        scale = observations.std()
    else:
        raise ValueError(f"Unknown scale_by: {scale_by}")

    scaled = crps / (scale + 1e-8)
    return float(1.0 - scaled.mean())

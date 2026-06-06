"""Hill saturation — supports both numpy and pytensor computation."""

from __future__ import annotations
import numpy as np
import pytensor.tensor as pt


def hill_np(spend: float | np.ndarray, k: float) -> float | np.ndarray:
    """
    Hill saturation (Hill slope = 1): spend / (spend + k).

    k is the half-saturation point: hill(k, k) = 0.5.
    """
    return spend / (spend + k)


def hill(spend: pt.TensorLike, k: pt.TensorLike) -> pt.TensorVariable:
    """
    Hill saturation for PyMC models (pytensor computation).

    spend / (spend + k)  — element-wise, Hill slope fixed at 1.
    """
    return spend / (spend + k)

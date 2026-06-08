"""Adstock (carryover) transforms — pure NumPy, applied before PyMC model."""

from __future__ import annotations
import numpy as np
from scipy.signal import fftconvolve


def negbin_adstock_weights(peak_day: int, half_life: float, max_lag: int = 90) -> np.ndarray:
    """
    Shifted-exponential decay adstock weights peaking at peak_day.

    Returns normalized weights w[0..max_lag] where w[lag] gives the fraction
    of spend on day t-lag that contributes to effect on day t.
    """
    lags = np.arange(max_lag + 1, dtype=float)
    if peak_day == 0:
        w = np.zeros(max_lag + 1)
        w[0] = 1.0
        return w

    decay = 0.5 ** (1.0 / half_life)
    rising = decay ** (peak_day - lags) * (lags / (peak_day + 1))
    falling = decay ** (lags - peak_day)
    w = np.where(lags <= peak_day, rising, falling)
    w = np.maximum(w, 0.0)
    return w / w.sum()


def apply_adstock(
    spend: np.ndarray,
    peak_day: int,
    half_life: float,
    max_lag: int = 90,
) -> np.ndarray:
    """
    Apply adstock transform to a 1-D spend series.

    adstocked[t] = sum_{lag=0}^{max_lag} weights[lag] * spend[t - lag]

    Uses FFT convolution for efficiency. Output length equals input length.
    """
    weights = negbin_adstock_weights(peak_day, half_life, max_lag)
    T = len(spend)
    L = len(weights) - 1
    padded = np.concatenate([np.zeros(L), spend])
    conv = fftconvolve(padded, weights, mode="valid")
    return conv[:T]


def adstock_all_channels(
    spend_matrix: np.ndarray,
    peak_days: list[int],
    half_lives: list[float],
    max_lag: int = 90,
) -> np.ndarray:
    """
    Apply channel-specific adstock to a (T, C) spend matrix.

    Returns (T, C) adstocked spend.
    """
    T, C = spend_matrix.shape
    result = np.empty_like(spend_matrix)
    for c in range(C):
        result[:, c] = apply_adstock(spend_matrix[:, c], peak_days[c], half_lives[c], max_lag)
    return result


def make_adstock_toeplitz(T: int, weights: np.ndarray) -> np.ndarray:
    """
    Build a (T, T) lower-triangular Toeplitz adstock matrix.

    result[t, s] = weights[t-s]  if t >= s and t-s < len(weights), else 0.
    Enables in-model adstock: adstocked[t] = Σ_s W[t,s] * effect[s] = W @ effect
    """
    L = len(weights)
    W = np.zeros((T, T), dtype=np.float64)
    for lag in range(L):
        if lag == 0:
            diag_idx = np.arange(T)
        else:
            diag_idx = np.arange(lag, T)
        W[diag_idx, diag_idx - lag] = weights[lag]
    return W


def adstock_pytensor(effect: "pt.TensorVariable", toeplitz: np.ndarray) -> "pt.TensorVariable":
    """
    Apply adstock to a (T,) pytensor effect tensor using a pre-built Toeplitz matrix.
    Equivalent to W @ effect. Gradient flows through effect only (W is constant).
    """
    import pytensor.tensor as pt
    W = pt.as_tensor_variable(toeplitz)
    return pt.dot(W, effect)

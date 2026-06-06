"""Stability loop evaluation — compare HDI intervals between model runs."""

from __future__ import annotations
import numpy as np
import arviz as az


def compute_interval_overlap(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    hdi_prob: float = 0.5,
) -> float:
    """Compute fractional overlap of HDI intervals. overlap = intersection / union."""
    hdi_a = az.hdi(samples_a, prob=hdi_prob)
    hdi_b = az.hdi(samples_b, prob=hdi_prob)

    lo_a, hi_a = float(hdi_a[0]), float(hdi_a[1])
    lo_b, hi_b = float(hdi_b[0]), float(hdi_b[1])

    intersection_lo = max(lo_a, lo_b)
    intersection_hi = min(hi_a, hi_b)
    intersection = max(0.0, intersection_hi - intersection_lo)

    union_lo = min(lo_a, lo_b)
    union_hi = max(hi_a, hi_b)
    union = union_hi - union_lo

    if union < 1e-10:
        return 1.0
    return intersection / union


def compute_stability_report(
    channel_samples: dict[str, tuple[np.ndarray, np.ndarray]],
    hdi_probs: tuple[float, ...] = (0.5, 0.95),
) -> dict[str, dict]:
    """
    Compute stability metrics for each channel between two model runs.

    Args:
        channel_samples: dict mapping channel name → (samples_week_n, samples_week_n1)
        hdi_probs: HDI levels to evaluate overlap at

    Returns:
        dict: channel → {"overlap_50": float, "overlap_95": float, "mean_overlap": float, "stable": bool}
    """
    report = {}
    for ch, (s_n, s_n1) in channel_samples.items():
        overlaps = {
            f"overlap_{int(p*100)}": compute_interval_overlap(s_n, s_n1, hdi_prob=p)
            for p in hdi_probs
        }
        mean_overlap = float(np.mean(list(overlaps.values())))
        report[ch] = {
            **overlaps,
            "mean_overlap": mean_overlap,
            "stable": 0.75 <= mean_overlap <= 0.95,
        }
    return report

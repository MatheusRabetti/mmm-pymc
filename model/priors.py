"""
Prior beliefs for the fintech MMM.
"""

from __future__ import annotations

CHANNEL_PRIORS: dict[str, dict] = {
    "TV": {
        "roi_lb": 0.5,   "roi_ub": 8.0,
        "saturation_k": 250_000,
        "saturation_k_sigma": 0.6,
    },
    "YouTube": {
        "roi_lb": 0.5,   "roi_ub": 7.0,
        "saturation_k": 100_000,
        "saturation_k_sigma": 0.5,
    },
    "Meta Prospecting": {
        "roi_lb": 0.3,   "roi_ub": 6.0,
        "saturation_k": 50_000,
        "saturation_k_sigma": 0.5,
    },
    "TikTok": {
        "roi_lb": 0.2,   "roi_ub": 5.0,
        "saturation_k": 35_000,
        "saturation_k_sigma": 0.5,
    },
    "Display": {
        "roi_lb": 0.2,   "roi_ub": 4.0,
        "saturation_k": 30_000,
        "saturation_k_sigma": 0.5,
    },
    "Podcast": {
        "roi_lb": 0.3,   "roi_ub": 6.0,
        "saturation_k": 25_000,
        "saturation_k_sigma": 0.5,
    },
    "Brand Search": {
        "roi_lb": 1.0,   "roi_ub": 10.0,
        "saturation_k": 20_000,
        "saturation_k_sigma": 0.4,
    },
    "Affiliate": {
        "roi_lb": 0.5,   "roi_ub": 8.0,
        "saturation_k": 15_000,
        "saturation_k_sigma": 0.4,
    },
    "Marketplace": {
        "roi_lb": 0.5,   "roi_ub": 7.0,
        "saturation_k": 15_000,
        "saturation_k_sigma": 0.4,
    },
}

import math as _math


def _add_log_bounds(priors: dict) -> dict:
    """Add log-scale ROI bounds derived from linear-scale bounds."""
    for ch, p in priors.items():
        p["roi_lb_log"] = _math.log(p["roi_lb"])
        p["roi_ub_log"] = _math.log(p["roi_ub"])
    return priors


CHANNEL_PRIORS = _add_log_bounds(CHANNEL_PRIORS)

# CPA priors: expected cost per account creation per channel ($ per signup).
# Lower = more efficient. Soft priors — data can override.
CPA_PRIORS: dict[str, dict] = {
    "TV":               {"cpa_lb":  20.0,  "cpa_ub": 300.0},
    "YouTube":          {"cpa_lb":  15.0,  "cpa_ub": 200.0},
    "Meta Prospecting": {"cpa_lb":  10.0,  "cpa_ub": 150.0},
    "TikTok":           {"cpa_lb":   8.0,  "cpa_ub": 120.0},
    "Display":          {"cpa_lb":  15.0,  "cpa_ub": 200.0},
    "Podcast":          {"cpa_lb":  20.0,  "cpa_ub": 250.0},
    "Brand Search":     {"cpa_lb":   5.0,  "cpa_ub":  80.0},
    "Affiliate":        {"cpa_lb":  10.0,  "cpa_ub": 100.0},
    "Marketplace":      {"cpa_lb":  10.0,  "cpa_ub": 100.0},
}

# Per-channel effect scale (account creations per saturated-spend unit).
# Fixed domain hyperparameters that map the unitless Hill output (∈[0,1]) and the
# ROI multiplier β (≈roi_lb..roi_ub) into KPI magnitude:
#     effect_c,t = EFFECT_SCALE[c] · β_c,t · hill(spend_c,t, k_c)
# Holding the scale fixed keeps β interpretable as ROI (so experiment-lift
# calibration and CPA priors stay valid) while letting channels reach the
# observed account-creation magnitude (mean ≈ 8.6k/day nationally).
EFFECT_SCALE: dict[str, float] = {
    "TV":               600.0,
    "YouTube":          350.0,
    "Meta Prospecting": 450.0,
    "TikTok":           280.0,
    "Display":          160.0,
    "Podcast":          220.0,
    "Brand Search":     700.0,
    "Affiliate":        380.0,
    "Marketplace":      300.0,
}

ADSTOCK_PARAMS: dict[str, dict] = {
    "TV":               {"peak_day": 7,  "half_life": 14},
    "YouTube":          {"peak_day": 4,  "half_life": 8},
    "Meta Prospecting": {"peak_day": 2,  "half_life": 4},
    "TikTok":           {"peak_day": 1,  "half_life": 2},
    "Display":          {"peak_day": 1,  "half_life": 2},
    "Podcast":          {"peak_day": 5,  "half_life": 10},
    "Brand Search":     {"peak_day": 0,  "half_life": 1},
    "Affiliate":        {"peak_day": 0,  "half_life": 1},
    "Marketplace":      {"peak_day": 0,  "half_life": 1},
}

INDIRECT_STRUCTURE: list[tuple[str, str]] = [
    ("TV",               "Brand Search"),
    ("TV",               "Affiliate"),
    ("YouTube",          "Brand Search"),
    ("YouTube",          "Marketplace"),
    ("Meta Prospecting", "Brand Search"),
    ("Meta Prospecting", "Affiliate"),
    ("TikTok",           "Brand Search"),
]

MODEL_CONFIG = {
    "burn_in": 60,
    "organic_share_lb": 0.25,
    "organic_share_ub": 0.55,
    "nb_alpha_sigma": 20.0,
}

import numpy as np
import pymc as pm
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from data.loader import MMMData


def prior_predictive_check(model: pm.Model, data: "MMMData", n_samples: int = 200) -> dict:
    """
    Validate priors by sampling from prior predictive and checking realism.

    Returns dict with pass/fail flags and summary statistics.
    """
    burn_in = MODEL_CONFIG["burn_in"]
    observed_mean = data.account_creations.values[burn_in:].mean()

    with model:
        idata = pm.sample_prior_predictive(draws=n_samples, random_seed=99)

    pp_obs = idata.prior_predictive["obs"].values.squeeze()  # (n_samples, T_fit)

    pp_mean = float(pp_obs.mean())
    pp_min  = float(pp_obs.min())
    pp_max  = float(pp_obs.max())

    mean_in_range = (0.1 * observed_mean) < pp_mean < (10.0 * observed_mean)
    any_negative  = pp_min < 0

    report = {
        "pp_mean": pp_mean,
        "pp_min": pp_min,
        "pp_max": pp_max,
        "observed_mean": observed_mean,
        "mean_in_range": mean_in_range,
        "any_negative": any_negative,
        "passes": mean_in_range and not any_negative,
    }
    return report

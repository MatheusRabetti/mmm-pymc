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

"""Load fintech MMM dataset, aggregate to national-daily, validate."""

from __future__ import annotations
import pandas as pd
import numpy as np
from pathlib import Path
from dataclasses import dataclass

DATASET_DIR = Path("fintech_mmm_dataset_v1")
TRUTH_DIR = DATASET_DIR / "truth"

GEN_CHANNELS = ["TV", "YouTube", "Meta Prospecting", "TikTok", "Display", "Podcast"]
CAP_CHANNELS = ["Brand Search", "Affiliate", "Marketplace"]
ALL_CHANNELS = GEN_CHANNELS + CAP_CHANNELS
PRODUCTS = ["Checking", "Savings", "Personal Loan", "Credit Card"]
GEOS = ["California", "Texas", "Florida", "New York", "Illinois"]


@dataclass
class MMMData:
    dates: pd.DatetimeIndex          # (T,)
    spend: pd.DataFrame              # (T, n_channels) — national daily spend
    account_creations: pd.Series     # (T,)
    funded_accounts: pd.Series       # (T,)
    promotions: pd.DataFrame         # (T, n_promos) — binary indicators
    macro: pd.DataFrame              # (T, n_macro)
    experiments: pd.DataFrame        # experiment registry
    truth: dict[str, pd.DataFrame]  # ground truth for validation


def load_dataset(dataset_dir: Path = DATASET_DIR) -> MMMData:
    spend_raw = pd.read_csv(dataset_dir / "marketing_spend.csv", parse_dates=["date"])
    ac_raw    = pd.read_csv(dataset_dir / "account_creations.csv", parse_dates=["date"])
    fa_raw    = pd.read_csv(dataset_dir / "funded_accounts.csv", parse_dates=["date"])
    promo_raw = pd.read_csv(dataset_dir / "promotion_calendar.csv", parse_dates=["start_date", "end_date"])
    macro_raw = pd.read_csv(dataset_dir / "macro_variables.csv", parse_dates=["date"])
    exp_raw   = pd.read_csv(dataset_dir / "experiment_registry.csv", parse_dates=["start_date", "end_date"])

    # Aggregate to national daily
    spend = (
        spend_raw.groupby(["date", "channel"])["spend"]
        .sum()
        .unstack("channel")
        .reindex(columns=ALL_CHANNELS)
        .sort_index()
    )
    dates = pd.DatetimeIndex(spend.index)

    ac = ac_raw.groupby("date")["account_creations"].sum().reindex(dates)
    fa = fa_raw.groupby("date")["funded_accounts"].sum().reindex(dates)
    macro = macro_raw.set_index("date").reindex(dates)

    # Build binary promotion indicators
    promo_names = promo_raw["promotion"].unique()
    promo_df = pd.DataFrame(0, index=dates, columns=promo_names)
    for _, row in promo_raw.iterrows():
        mask = (dates >= row["start_date"]) & (dates <= row["end_date"])
        promo_df.loc[mask, row["promotion"]] += 1
    promo_df = promo_df.clip(upper=1)

    # Validation
    assert (spend >= 0).all().all(), "Negative spend detected"
    assert (ac >= 0).all(), "Negative account creations detected"
    assert (fa >= 0).all(), "Negative funded accounts detected"
    assert (fa <= ac).all(), "funded_accounts > account_creations"

    # Load ground truth
    truth = {
        "roi":              pd.read_csv(TRUTH_DIR / "true_roi.csv", parse_dates=["date"]),
        "saturation":       pd.read_csv(TRUTH_DIR / "true_saturation.csv"),
        "adstock":          pd.read_csv(TRUTH_DIR / "true_adstock.csv"),
        "indirect_effects": pd.read_csv(TRUTH_DIR / "true_indirect_effects.csv"),
        "baseline":         pd.read_csv(TRUTH_DIR / "true_baseline.csv", parse_dates=["date"]),
        "funding_rates":    pd.read_csv(TRUTH_DIR / "true_funding_rates.csv"),
    }

    return MMMData(
        dates=dates,
        spend=spend,
        account_creations=ac,
        funded_accounts=fa,
        promotions=promo_df,
        macro=macro,
        experiments=exp_raw,
        truth=truth,
    )

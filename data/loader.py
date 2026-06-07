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


from dataclasses import dataclass as _dataclass_alias


@_dataclass_alias
class HierarchicalMMMData:
    """Geo × Product level data for hierarchical MMM."""
    dates: pd.DatetimeIndex     # (T_fit,)
    geos: list                  # length G=5
    products: list              # length P=4
    channels: list              # length C=9
    spend_gp: np.ndarray        # (T_fit, G, P, C)
    ac_gp: np.ndarray           # (T_fit, G, P)
    fa_gp: np.ndarray           # (T_fit, G, P)
    geo_population: np.ndarray  # (G,)
    geo_economic: np.ndarray    # (G,)


def load_hierarchical_data(
    dataset_dir: Path = DATASET_DIR,
    burn_in: int = 60,
) -> HierarchicalMMMData:
    """
    Load and reshape CSVs into geo × product arrays.

    Returns HierarchicalMMMData with spend_gp of shape (T_fit, G, P, C).
    Uses vectorized pandas operations for speed.
    """
    spend_raw = pd.read_csv(dataset_dir / "marketing_spend.csv", parse_dates=["date"])
    ac_raw    = pd.read_csv(dataset_dir / "account_creations.csv", parse_dates=["date"])
    fa_raw    = pd.read_csv(dataset_dir / "funded_accounts.csv", parse_dates=["date"])
    geo_raw   = pd.read_csv(dataset_dir / "geo_dimension.csv")

    all_dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    fit_dates = all_dates[burn_in:]
    T_fit = len(fit_dates)

    G = len(GEOS)
    P = len(PRODUCTS)
    C = len(ALL_CHANNELS)

    geo_to_idx = {g: i for i, g in enumerate(GEOS)}
    prod_to_idx = {p: i for i, p in enumerate(PRODUCTS)}
    ch_to_idx   = {c: i for i, c in enumerate(ALL_CHANNELS)}

    # ── Spend (T_fit, G, P, C) ────────────────────────────────────────
    spend_gp = np.zeros((T_fit, G, P, C), dtype=np.float64)
    date_to_idx = {d: i for i, d in enumerate(fit_dates)}

    s = spend_raw[spend_raw["date"].isin(fit_dates)].copy()
    s["t"] = s["date"].map(date_to_idx)
    s["g"] = s["geo"].map(geo_to_idx)
    s["p"] = s["product"].map(prod_to_idx)
    s["c"] = s["channel"].map(ch_to_idx)
    s = s.dropna(subset=["t", "g", "p", "c"])
    s = s.astype({"t": int, "g": int, "p": int, "c": int})
    spend_gp[s["t"].values, s["g"].values, s["p"].values, s["c"].values] = s["spend"].values

    # ── Account creations (T_fit, G, P) ───────────────────────────────
    ac_gp = np.zeros((T_fit, G, P), dtype=np.float64)
    a = ac_raw[ac_raw["date"].isin(fit_dates)].copy()
    a["t"] = a["date"].map(date_to_idx)
    a["g"] = a["geo"].map(geo_to_idx)
    a["p"] = a["product"].map(prod_to_idx)
    a = a.dropna(subset=["t", "g", "p"])
    a = a.astype({"t": int, "g": int, "p": int})
    ac_gp[a["t"].values, a["g"].values, a["p"].values] = a["account_creations"].values

    # ── Funded accounts (T_fit, G, P) ─────────────────────────────────
    fa_gp = np.zeros((T_fit, G, P), dtype=np.float64)
    f = fa_raw[fa_raw["date"].isin(fit_dates)].copy()
    f["t"] = f["date"].map(date_to_idx)
    f["g"] = f["geo"].map(geo_to_idx)
    f["p"] = f["product"].map(prod_to_idx)
    f = f.dropna(subset=["t", "g", "p"])
    f = f.astype({"t": int, "g": int, "p": int})
    fa_gp[f["t"].values, f["g"].values, f["p"].values] = f["funded_accounts"].values

    # ── Geo dimension ─────────────────────────────────────────────────
    geo_df   = geo_raw.set_index("geo")
    geo_pop  = np.array([geo_df.loc[g, "population_index"] for g in GEOS])
    geo_econ = np.array([geo_df.loc[g, "economic_index"]   for g in GEOS])

    return HierarchicalMMMData(
        dates=fit_dates,
        geos=GEOS,
        products=PRODUCTS,
        channels=ALL_CHANNELS,
        spend_gp=spend_gp,
        ac_gp=ac_gp,
        fa_gp=fa_gp,
        geo_population=geo_pop,
        geo_economic=geo_econ,
    )

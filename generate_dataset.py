"""
Fintech MMM Benchmark Dataset Generator
Generates synthetic data with known latent structure for validating a Bayesian MMM.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import fftconvolve
import os

np.random.seed(42)

OUTPUT_DIR = "fintech_mmm_dataset_v1"
TRUTH_DIR = os.path.join(OUTPUT_DIR, "truth")
os.makedirs(TRUTH_DIR, exist_ok=True)

dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
N = len(dates)  # 1096
t_norm = np.arange(N) / N
doy = dates.dayofyear.values
dow = dates.dayofweek.values  # 0=Mon, 6=Sun

# ──────────────────────────────────────────────
# 1. DIMENSIONS
# ──────────────────────────────────────────────

GEO_INFO = [
    {"geo_id": "CA", "geo": "California",  "population_index": 1.45, "economic_index": 1.35},
    {"geo_id": "TX", "geo": "Texas",       "population_index": 1.20, "economic_index": 1.15},
    {"geo_id": "FL", "geo": "Florida",     "population_index": 1.05, "economic_index": 1.00},
    {"geo_id": "NY", "geo": "New York",    "population_index": 1.15, "economic_index": 1.25},
    {"geo_id": "IL", "geo": "Illinois",    "population_index": 0.75, "economic_index": 0.90},
]
PRODUCT_INFO = [
    {"product_id": "CHK", "product": "Checking",      "family": "Banking"},
    {"product_id": "SAV", "product": "Savings",        "family": "Banking"},
    {"product_id": "PL",  "product": "Personal Loan",  "family": "Credit"},
    {"product_id": "CC",  "product": "Credit Card",    "family": "Credit"},
]
CHANNEL_INFO = [
    {"channel": "TV",                "channel_type": "Demand Generation"},
    {"channel": "YouTube",           "channel_type": "Demand Generation"},
    {"channel": "Meta Prospecting",  "channel_type": "Demand Generation"},
    {"channel": "TikTok",            "channel_type": "Demand Generation"},
    {"channel": "Display",           "channel_type": "Demand Generation"},
    {"channel": "Podcast",           "channel_type": "Demand Generation"},
    {"channel": "Brand Search",      "channel_type": "Demand Capture"},
    {"channel": "Affiliate",         "channel_type": "Demand Capture"},
    {"channel": "Marketplace",       "channel_type": "Demand Capture"},
]

geo_df     = pd.DataFrame(GEO_INFO)
product_df = pd.DataFrame(PRODUCT_INFO)
channel_df = pd.DataFrame(CHANNEL_INFO)

geo_df.to_csv(os.path.join(OUTPUT_DIR, "geo_dimension.csv"), index=False)
product_df.to_csv(os.path.join(OUTPUT_DIR, "product_dimension.csv"), index=False)
channel_df.to_csv(os.path.join(OUTPUT_DIR, "channel_dimension.csv"), index=False)

GEOS     = [g["geo"]     for g in GEO_INFO]
PRODUCTS = [p["product"] for p in PRODUCT_INFO]
GEN_CHANNELS = ["TV", "YouTube", "Meta Prospecting", "TikTok", "Display", "Podcast"]
CAP_CHANNELS = ["Brand Search", "Affiliate", "Marketplace"]
ALL_CHANNELS = GEN_CHANNELS + CAP_CHANNELS

geo_pop  = {g["geo"]: g["population_index"] for g in GEO_INFO}
geo_econ = {g["geo"]: g["economic_index"]   for g in GEO_INFO}

# ──────────────────────────────────────────────
# 2. TRUE SATURATION
# ──────────────────────────────────────────────

SAT_K = {
    "TV": 250_000, "YouTube": 100_000, "Meta Prospecting": 50_000,
    "TikTok": 35_000, "Display": 30_000, "Podcast": 25_000,
    "Brand Search": 20_000, "Affiliate": 15_000, "Marketplace": 15_000,
}
pd.DataFrame([{"channel": c, "saturation_k": SAT_K[c]} for c in ALL_CHANNELS])\
  .to_csv(os.path.join(TRUTH_DIR, "true_saturation.csv"), index=False)

# ──────────────────────────────────────────────
# 3. TRUE ADSTOCK
# ──────────────────────────────────────────────

ADSTOCK = {
    "TV":               {"peak_day": 7, "half_life": 14},
    "YouTube":          {"peak_day": 4, "half_life": 8},
    "Meta Prospecting": {"peak_day": 2, "half_life": 4},
    "TikTok":           {"peak_day": 1, "half_life": 2},
    "Display":          {"peak_day": 1, "half_life": 2},
    "Podcast":          {"peak_day": 5, "half_life": 10},
    "Brand Search":     {"peak_day": 0, "half_life": 1},
    "Affiliate":        {"peak_day": 0, "half_life": 1},
    "Marketplace":      {"peak_day": 0, "half_life": 1},
}
pd.DataFrame([{"channel": c, **ADSTOCK[c]} for c in ALL_CHANNELS])\
  .to_csv(os.path.join(TRUTH_DIR, "true_adstock.csv"), index=False)

# ──────────────────────────────────────────────
# 4. TRUE INDIRECT EFFECTS
# ──────────────────────────────────────────────

INDIRECT = [
    {"generation_channel": "TV",               "capture_channel": "Brand Search", "alpha": 0.30},
    {"generation_channel": "TV",               "capture_channel": "Affiliate",    "alpha": 0.15},
    {"generation_channel": "YouTube",          "capture_channel": "Brand Search", "alpha": 0.20},
    {"generation_channel": "YouTube",          "capture_channel": "Marketplace",  "alpha": 0.12},
    {"generation_channel": "Meta Prospecting", "capture_channel": "Brand Search", "alpha": 0.18},
    {"generation_channel": "Meta Prospecting", "capture_channel": "Affiliate",    "alpha": 0.10},
    {"generation_channel": "TikTok",           "capture_channel": "Brand Search", "alpha": 0.10},
]
pd.DataFrame(INDIRECT).to_csv(os.path.join(TRUTH_DIR, "true_indirect_effects.csv"), index=False)

# ──────────────────────────────────────────────
# 5. TRUE FUNDING RATES
# ──────────────────────────────────────────────

BASE_FUNDING = {"Checking": 0.45, "Savings": 0.50, "Personal Loan": 0.35, "Credit Card": 0.40}
CH_QUALITY   = {
    "TV": 1.15, "YouTube": 1.10, "Meta Prospecting": 0.90, "TikTok": 0.80,
    "Display": 0.95, "Podcast": 1.05, "Brand Search": 1.25, "Affiliate": 1.00,
    "Marketplace": 1.00,
}
MED_DAYS     = {
    "TV": 21, "YouTube": 14, "Meta Prospecting": 10, "TikTok": 7,
    "Display": 10, "Podcast": 14, "Brand Search": 5, "Affiliate": 7, "Marketplace": 7,
}

funding_rows = [
    {"channel": ch, "product": prod,
     "funding_rate": round(min(BASE_FUNDING[prod] * CH_QUALITY[ch], 0.90), 4),
     "median_days_to_fund": MED_DAYS[ch]}
    for ch in ALL_CHANNELS for prod in PRODUCTS
]
funding_df = pd.DataFrame(funding_rows)
funding_df.to_csv(os.path.join(TRUTH_DIR, "true_funding_rates.csv"), index=False)
fr_lookup = funding_df.set_index(["channel", "product"])["funding_rate"].to_dict()

# ──────────────────────────────────────────────
# 6. MACRO VARIABLES
# ──────────────────────────────────────────────

rng = np.random.default_rng(0)

interest_rate = np.clip(
    4.0 + 1.5 * t_norm + 0.3 * np.sin(2*np.pi * t_norm * 2) + 0.1 * rng.standard_normal(N),
    3.5, 6.5)
inflation = np.clip(
    3.0 + 2.0 * np.exp(-0.5*((t_norm - 0.35)/0.2)**2) - 0.5*t_norm + 0.15*rng.standard_normal(N),
    1.5, 6.0)
consumer_confidence = np.clip(
    90 + 10*np.sin(2*np.pi*t_norm) - 5*t_norm + 3*rng.standard_normal(N),
    60, 120)
unemployment = np.clip(
    4.0 - 0.5*t_norm + 0.5*np.sin(2*np.pi*t_norm*1.5) + 0.1*rng.standard_normal(N),
    3.0, 6.0)
competitor_spend = np.clip(
    100 + 20*t_norm + 5*np.sin(2*np.pi*doy/365) + 3*rng.standard_normal(N),
    80, 150)

macro_df = pd.DataFrame({
    "date": dates.date,
    "interest_rate": np.round(interest_rate, 3),
    "inflation": np.round(inflation, 3),
    "consumer_confidence": np.round(consumer_confidence, 1),
    "unemployment": np.round(unemployment, 3),
    "competitor_spend_index": np.round(competitor_spend, 2),
})
macro_df.to_csv(os.path.join(OUTPUT_DIR, "macro_variables.csv"), index=False)

# ──────────────────────────────────────────────
# 7. PROMOTION CALENDAR
# ──────────────────────────────────────────────

promos = []
for yr in [2022, 2023, 2024]:
    promos += [
        {"promotion": "Tax Season",    "start_date": f"{yr}-02-01", "end_date": f"{yr}-04-15"},
        {"promotion": "Memorial Day",  "start_date": f"{yr}-05-25", "end_date": f"{yr}-05-31"},
        {"promotion": "Back To School","start_date": f"{yr}-08-01", "end_date": f"{yr}-09-10"},
        {"promotion": "Black Friday",  "start_date": f"{yr}-11-25", "end_date": f"{yr}-11-29"},
        {"promotion": "Cyber Monday",  "start_date": f"{yr}-11-28", "end_date": f"{yr}-12-01"},
        {"promotion": "Christmas",     "start_date": f"{yr}-12-15", "end_date": f"{yr}-12-31"},
    ]
promo_df = pd.DataFrame(promos)
promo_df.to_csv(os.path.join(OUTPUT_DIR, "promotion_calendar.csv"), index=False)

PROMO_BOOST = {
    "Tax Season": 1.20, "Memorial Day": 1.10, "Back To School": 1.15,
    "Black Friday": 1.40, "Cyber Monday": 1.35, "Christmas": 1.25,
}
promo_effect = np.ones(N)
for _, row in promo_df.iterrows():
    mask = (dates >= row["start_date"]) & (dates <= row["end_date"])
    promo_effect[mask] *= PROMO_BOOST[row["promotion"]]

# ──────────────────────────────────────────────
# 8. ADSTOCK HELPERS
# ──────────────────────────────────────────────

def make_adstock_weights(peak_day, half_life, max_lag=90):
    """Shifted exponential decay peaking at peak_day."""
    lags = np.arange(max_lag + 1, dtype=float)
    if peak_day == 0:
        w = np.zeros(max_lag + 1)
        w[0] = 1.0
        return w
    decay = 0.5 ** (1.0 / half_life)
    w = np.where(lags <= peak_day,
                 decay ** (peak_day - lags) * (lags / (peak_day + 1)),
                 decay ** (lags - peak_day))
    return w / w.sum()

def apply_adstock(spend, peak_day, half_life, max_lag=90):
    w = make_adstock_weights(peak_day, half_life, max_lag)
    L = len(w) - 1
    padded = np.concatenate([np.zeros(L), spend])
    # fftconvolve in 'valid' mode: output[t] = sum_{lag} w[lag] * padded[t+L-lag]
    conv = fftconvolve(padded, w[::-1], mode="valid")
    return conv[:N]

def hill(x, k, slope=2.0):
    return x**slope / (k**slope + x**slope)

# ──────────────────────────────────────────────
# 9. TRUE TIME-VARYING ROI
# ──────────────────────────────────────────────

BASE_ROI = {
    "TV": 3.5, "YouTube": 2.8, "Meta Prospecting": 2.0, "TikTok": 1.5,
    "Display": 1.2, "Podcast": 2.2, "Brand Search": 4.0, "Affiliate": 3.0, "Marketplace": 2.5,
}

def time_varying_roi(channel, seed):
    rng_r = np.random.default_rng(seed)
    base = BASE_ROI[channel]
    if channel == "TV":
        # Higher ROI in Q4
        roi = base + 0.6*np.sin(2*np.pi*(doy - 180)/365) + 0.15*t_norm + 0.04*rng_r.standard_normal(N)
    elif channel == "Meta Prospecting":
        # Creative fatigue 8-week cycles
        roi = base + 0.5*np.sin(2*np.pi*t_norm*12) - 0.25*t_norm + 0.05*rng_r.standard_normal(N)
    elif channel in ("Brand Search", "Marketplace"):
        roi = base + 0.02*rng_r.standard_normal(N)
    else:
        roi = base + 0.3*np.sin(2*np.pi*doy/365) + 0.1*t_norm + 0.04*rng_r.standard_normal(N)
    return np.maximum(roi, 0.5)

roi_records = []
for i, ch in enumerate(ALL_CHANNELS):
    roi_vals = time_varying_roi(ch, seed=100 + i)
    roi_records.append(pd.DataFrame({
        "date": dates.date, "channel": ch, "roi": np.round(roi_vals, 4)
    }))

roi_df = pd.concat(roi_records, ignore_index=True)
roi_df.to_csv(os.path.join(TRUTH_DIR, "true_roi.csv"), index=False)
print("✓ true_roi.csv")

roi_national = {ch: time_varying_roi(ch, seed=100 + i) for i, ch in enumerate(ALL_CHANNELS)}

# ──────────────────────────────────────────────
# 10. NATIONAL SPEND PER CHANNEL
# ──────────────────────────────────────────────

CH_BASE_SPEND = {
    "TV": 150_000, "YouTube": 70_000, "Meta Prospecting": 38_000,
    "TikTok": 20_000, "Display": 18_000, "Podcast": 13_000,
}
CAP_BASE_SPEND = {"Brand Search": 38_000, "Affiliate": 18_000, "Marketplace": 13_000}

def weekly_mult(channel):
    if channel == "TV":
        return np.array([0.95, 0.95, 0.95, 1.00, 1.10, 1.25, 0.80])[dow]
    return np.array([1.05, 1.05, 1.05, 1.05, 1.05, 0.90, 0.80])[dow]

def annual_mult(channel):
    if channel == "TV":
        return 1 + 0.30*np.sin(2*np.pi*(doy - 200)/365)
    elif channel in ("TikTok", "YouTube", "Meta Prospecting"):
        return 1 + 0.20*np.sin(2*np.pi*(doy - 150)/365)
    elif channel == "Display":
        return 1 + 0.15*np.sin(2*np.pi*(doy - 120)/365)
    else:
        return 1 + 0.10*np.sin(2*np.pi*doy/365)

def growth_mult(channel):
    if channel in ("TikTok", "YouTube"):
        return 1 + 0.45*t_norm
    elif channel in ("TV", "Podcast"):
        return 1 + 0.10*t_norm
    else:
        return 1 + 0.22*t_norm

rng_sp = np.random.default_rng(7)
nat_spend = {}
for ch in GEN_CHANNELS:
    noise = np.exp(0.05 * rng_sp.standard_normal(N))
    s = CH_BASE_SPEND[ch] * annual_mult(ch) * weekly_mult(ch) * growth_mult(ch) * promo_effect * noise
    nat_spend[ch] = np.maximum(s, 0)

# Adstocked gen spend for indirect effect computation
adstocked_nat = {}
for ch in GEN_CHANNELS:
    adstocked_nat[ch] = apply_adstock(nat_spend[ch], ADSTOCK[ch]["peak_day"], ADSTOCK[ch]["half_life"])

# Build induced capture channel spend
for cap_ch in CAP_CHANNELS:
    base = CAP_BASE_SPEND[cap_ch] * weekly_mult(cap_ch) * (1 + 0.20*t_norm) * promo_effect
    induced = np.zeros(N)
    for fx in INDIRECT:
        if fx["capture_channel"] == cap_ch:
            induced += fx["alpha"] * adstocked_nat[fx["generation_channel"]] * 0.08
    noise = np.exp(0.03 * rng_sp.standard_normal(N))
    nat_spend[cap_ch] = np.maximum((base + induced) * noise, 0)

# ──────────────────────────────────────────────
# 11. GEO x PRODUCT SPEND (marketing_spend.csv)
# ──────────────────────────────────────────────

total_geo_w = sum(geo_pop[g] * geo_econ[g] for g in GEOS)
geo_share = {g: geo_pop[g] * geo_econ[g] / total_geo_w for g in GEOS}
prod_share = {"Checking": 0.30, "Savings": 0.20, "Personal Loan": 0.25, "Credit Card": 0.25}

spend_parts = []
rng_gp = np.random.default_rng(13)
for ch in ALL_CHANNELS:
    for geo in GEOS:
        for prod in PRODUCTS:
            noise = np.exp(0.025 * rng_gp.standard_normal(N))
            s = nat_spend[ch] * geo_share[geo] * prod_share[prod] * noise
            s = np.round(np.maximum(s, 0), 2)
            spend_parts.append(pd.DataFrame({
                "date": dates.date, "geo": geo, "product": prod,
                "channel": ch, "spend": s
            }))

spend_df = pd.concat(spend_parts, ignore_index=True)
spend_df.to_csv(os.path.join(OUTPUT_DIR, "marketing_spend.csv"), index=False)
print("✓ marketing_spend.csv")

# ──────────────────────────────────────────────
# 12. BASELINE DEMAND (true_baseline.csv)
# ──────────────────────────────────────────────

PROD_BASE = {"Checking": 800, "Savings": 600, "Personal Loan": 400, "Credit Card": 700}
cc_idx = (consumer_confidence - 90) / 20
ir_idx = (interest_rate - 4.5) / 2

baseline_parts = []
rng_bl = np.random.default_rng(21)
for geo in GEOS:
    for prod in PRODUCTS:
        ns = geo_share[geo] * sum(geo_share.values())  # proportional share
        geo_factor = geo_pop[geo] * geo_econ[geo] / total_geo_w
        if prod in ("Checking", "Savings"):
            seasonal = 0.15 * np.sin(2*np.pi*(doy - 60)/365)
        else:
            seasonal = (0.20*np.sin(2*np.pi*(doy - 30)/365)
                        + 0.10*np.sin(4*np.pi*doy/365))
        macro_eff = 0.05*cc_idx - 0.03*ir_idx
        trend     = 0.20*t_norm
        bl = PROD_BASE[prod] * geo_factor * (1 + seasonal + trend + macro_eff)
        bl = np.maximum(bl, 5)
        baseline_parts.append(pd.DataFrame({
            "date": dates.date, "geo": geo, "product": prod,
            "baseline_demand": np.round(bl, 4)
        }))

baseline_df = pd.concat(baseline_parts, ignore_index=True)
baseline_df.to_csv(os.path.join(TRUTH_DIR, "true_baseline.csv"), index=False)
print("✓ true_baseline.csv")

# ──────────────────────────────────────────────
# 13. ACCOUNT CREATIONS (account_creations.csv)
# ──────────────────────────────────────────────

# Saturated + adstocked national channel contributions
CH_SCALE = {
    "TV": 600, "YouTube": 350, "Meta Prospecting": 450, "TikTok": 280,
    "Display": 160, "Podcast": 220, "Brand Search": 700, "Affiliate": 380, "Marketplace": 300,
}

ch_contrib_nat = {}
for ch in ALL_CHANNELS:
    ads = apply_adstock(nat_spend[ch], ADSTOCK[ch]["peak_day"], ADSTOCK[ch]["half_life"])
    sat = hill(ads, SAT_K[ch])
    ch_contrib_nat[ch] = roi_national[ch] * sat * CH_SCALE[ch]

bl_pivot = baseline_df.set_index(["date", "geo", "product"])["baseline_demand"]

ac_parts = []
rng_ac = np.random.default_rng(37)
for geo in GEOS:
    for prod in PRODUCTS:
        bl = baseline_df[(baseline_df["geo"] == geo) & (baseline_df["product"] == prod)]["baseline_demand"].values
        total_ch = sum(ch_contrib_nat[ch] * geo_share[geo] * prod_share[prod] for ch in ALL_CHANNELS)
        ac_raw = (bl + total_ch) * promo_effect
        ac_raw = np.maximum(ac_raw * np.exp(0.06*rng_ac.standard_normal(N)), 0)
        ac_int = np.round(ac_raw).astype(int)
        ac_parts.append(pd.DataFrame({
            "date": dates.date, "geo": geo, "product": prod,
            "account_creations": ac_int
        }))

ac_df = pd.concat(ac_parts, ignore_index=True)
ac_df.to_csv(os.path.join(OUTPUT_DIR, "account_creations.csv"), index=False)
print("✓ account_creations.csv")

# ──────────────────────────────────────────────
# 14. FUNDED ACCOUNTS (funded_accounts.csv)
# ──────────────────────────────────────────────

# Spend-share weighted funding rate per day per geo x product
spend_pivot = spend_df.pivot_table(
    index=["date", "geo", "product"], columns="channel", values="spend", aggfunc="sum"
).fillna(0)
spend_pivot.index = pd.MultiIndex.from_tuples(
    [(pd.Timestamp(d), g, p) for d, g, p in spend_pivot.index]
)

fa_parts = []
rng_fa = np.random.default_rng(53)

# Log-normal delay weights (peak ~14 days)
MAX_LAG_FA = 60
delay_days = np.arange(1, MAX_LAG_FA + 1, dtype=float)
delay_w = stats.lognorm.pdf(delay_days, s=0.55, scale=14)
delay_w /= delay_w.sum()

for geo in GEOS:
    for prod in PRODUCTS:
        ac_series = ac_df[(ac_df["geo"] == geo) & (ac_df["product"] == prod)]["account_creations"].values.astype(float)

        # Compute spend shares and weighted funding rate per day
        key_idx = [(pd.Timestamp(d), geo, prod) for d in dates.date]
        gp_spend_mat = spend_pivot.loc[key_idx].values  # shape (N, n_channels)
        gp_total = gp_spend_mat.sum(axis=1, keepdims=True).clip(min=1)
        shares = gp_spend_mat / gp_total  # (N, n_channels)

        ch_fr = np.array([fr_lookup[(ch, prod)] for ch in ALL_CHANNELS])
        weighted_fr = shares @ ch_fr  # (N,)

        expected_to_fund = ac_series * weighted_fr

        # Convolve with log-normal delay
        funded = np.zeros(N)
        for d_idx, w in enumerate(delay_w):
            lag = d_idx + 1
            funded[lag:] += expected_to_fund[:N - lag] * w

        funded = funded * np.exp(0.05 * rng_fa.standard_normal(N))
        funded = np.minimum(np.round(funded).astype(int), ac_series.astype(int))
        funded = np.maximum(funded, 0)

        fa_parts.append(pd.DataFrame({
            "date": dates.date, "geo": geo, "product": prod,
            "funded_accounts": funded
        }))

fa_df = pd.concat(fa_parts, ignore_index=True)
fa_df.to_csv(os.path.join(OUTPUT_DIR, "funded_accounts.csv"), index=False)
print("✓ funded_accounts.csv")

# ──────────────────────────────────────────────
# 15. EXPERIMENT REGISTRY
# ──────────────────────────────────────────────

pd.DataFrame([
    {"experiment_id": "META_GEO_2023_05",       "channel": "Meta Prospecting",
     "start_date": "2023-05-01", "end_date": "2023-05-28",
     "lift_estimate": 1.8, "standard_error": 0.3, "experiment_type": "Geo Experiment"},
    {"experiment_id": "YOUTUBE_HOLDOUT_2023_10", "channel": "YouTube",
     "start_date": "2023-10-01", "end_date": "2023-10-28",
     "lift_estimate": 2.5, "standard_error": 0.5, "experiment_type": "Holdout"},
    {"experiment_id": "TV_GEO_2024_03",          "channel": "TV",
     "start_date": "2024-03-01", "end_date": "2024-03-31",
     "lift_estimate": 3.1, "standard_error": 0.8, "experiment_type": "Geo Experiment"},
]).to_csv(os.path.join(OUTPUT_DIR, "experiment_registry.csv"), index=False)
print("✓ experiment_registry.csv")

# ──────────────────────────────────────────────
# 16. VALIDATION
# ──────────────────────────────────────────────

assert (spend_df["spend"] >= 0).all(),            "FAIL: negative spend"
assert (ac_df["account_creations"] >= 0).all(),   "FAIL: negative account creations"
assert (fa_df["funded_accounts"] >= 0).all(),      "FAIL: negative funded accounts"

merged = fa_df.merge(ac_df, on=["date", "geo", "product"])
assert (merged["funded_accounts"] <= merged["account_creations"]).all(), \
    "FAIL: funded > created"

print("\n✓ All validation checks passed")
print(f"\nFiles in {OUTPUT_DIR}/")
for f in sorted(os.listdir(OUTPUT_DIR)):
    if f.endswith(".csv"):
        print(f"  {f}")
print(f"\nFiles in {TRUTH_DIR}/")
for f in sorted(os.listdir(TRUTH_DIR)):
    print(f"  {f}")

print("\nRow counts:")
print(f"  marketing_spend:   {len(spend_df):>8,}")
print(f"  account_creations: {len(ac_df):>8,}")
print(f"  funded_accounts:   {len(fa_df):>8,}")
print(f"  macro_variables:   {len(macro_df):>8,}")
print(f"  true_roi:          {len(roi_df):>8,}")
print(f"  true_baseline:     {len(baseline_df):>8,}")

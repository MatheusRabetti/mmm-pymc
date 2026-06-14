"""Dashboard data loading — MMMData from disk, mock posterior for demo mode."""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from data.loader import load_dataset, MMMData, GEN_CHANNELS, CAP_CHANNELS, ALL_CHANNELS, DATASET_DIR


@dataclass
class MockPosterior:
    channel_names: list[str]
    baseline: np.ndarray               # (S, T_fit)
    channel_beta: np.ndarray           # (S, 9, T_fit) time-varying ROI
    channel_k: np.ndarray              # (S, 9) saturation thresholds
    channel_effect: np.ndarray         # (S, 9, T_fit) contributions
    indirect_alpha: dict[str, float]   # "gen → cap" → alpha
    mu: np.ndarray                     # (S, T_fit) total predicted AC
    obs: np.ndarray                    # (T_fit,) actual account creations
    # Stage-2 (funded accounts)
    funded_obs: np.ndarray             # (T_fit,) actual funded accounts
    mu_funded: np.ndarray              # (S, T_fit) predicted funded accounts
    funding_rate_df: pd.DataFrame      # channel × product funding rates (truth)
    # Effect scaling: effect = channel_scale · beta · hill(spend, k)
    channel_scale: np.ndarray = None   # (9,) fixed per-channel EFFECT_SCALE
    channel_spend_mean: np.ndarray = None  # (9,) mean daily spend per channel ($)


def load_data() -> MMMData:
    return load_dataset()


def inference_to_posterior(idata, data: MMMData, burn_in: int = 60) -> MockPosterior:
    """
    Convert a trained ArviZ InferenceData (from build_mmm + NUTS) into the
    MockPosterior interface the dashboard tabs consume.

    Assembles channel arrays in ALL_CHANNELS order:
      - 6 generation channels from direct_{ch}_beta / _k / _effect
      - 3 capture channels from indirect_cap{l}_beta / _k / _effect
    """
    from model.priors import INDIRECT_STRUCTURE

    post = idata.posterior

    def _flat(var: str) -> np.ndarray:
        """Flatten (chain, draw, ...) -> (S, ...)."""
        arr = post[var].values
        return arr.reshape((-1,) + arr.shape[2:])

    T_fit = post["mu"].shape[-1]
    baseline = _flat("baseline")            # (S, T_fit)
    mu       = _flat("mu")                   # (S, T_fit)
    S = mu.shape[0]
    N_CH = len(ALL_CHANNELS)

    channel_beta   = np.zeros((S, N_CH, T_fit))
    channel_k      = np.zeros((S, N_CH))
    channel_effect = np.zeros((S, N_CH, T_fit))

    # Generation channels: direct_{ch}_*
    for c, ch in enumerate(GEN_CHANNELS):
        cn = ch.replace(" ", "_").lower()
        channel_beta[:, c, :]   = _flat(f"direct_{cn}_beta")
        channel_k[:, c]         = _flat(f"direct_{cn}_k")
        channel_effect[:, c, :] = _flat(f"direct_{cn}_effect")

    # Capture channels: indirect_cap{l}_*
    for l, ch in enumerate(CAP_CHANNELS):
        c = len(GEN_CHANNELS) + l
        channel_beta[:, c, :]   = _flat(f"indirect_cap{l}_beta")
        channel_k[:, c]         = _flat(f"indirect_cap{l}_k")
        channel_effect[:, c, :] = _flat(f"indirect_cap{l}_effect")

    # Indirect alpha posterior means, keyed "gen → cap"
    indirect_alpha = {}
    for g, c in INDIRECT_STRUCTURE:
        label_clean = f"{g} → {c}".replace(" ", "_").replace("→", "to").lower()
        var = f"indirect_alpha_{label_clean}"
        if var in post.data_vars:
            indirect_alpha[f"{g} → {c}"] = float(post[var].values.mean())

    obs = data.account_creations.values[burn_in:burn_in + T_fit].astype(float)

    # Stage-1 model has no funded-account head; derive funded predictions the
    # same way the mock does (funding rate × log-normal delay applied to obs),
    # so the Multi-Stage tab stays functional with the trained Stage-1 posterior.
    funded_obs = data.funded_accounts.values[burn_in:burn_in + T_fit].astype(float)
    try:
        funding_rate_df = pd.read_csv(DATASET_DIR / "truth" / "true_funding_rates.csv")
        mean_fr = float(funding_rate_df["funding_rate"].mean())
    except Exception:
        funding_rate_df = pd.DataFrame(
            columns=["channel", "product", "funding_rate", "median_days_to_fund"])
        mean_fr = 0.42

    from scipy.signal import fftconvolve
    from scipy.stats import lognorm as _lognorm
    _delay_days = np.arange(1, 61, dtype=float)
    _delay_w = _lognorm.pdf(_delay_days, s=0.55, scale=14)
    _delay_w /= _delay_w.sum()
    # Apply the same delay kernel to each posterior mu draw → predicted funded
    mu_funded = np.zeros((S, T_fit))
    for s in range(S):
        padded = np.concatenate([np.zeros(60), mu[s]])
        conv = fftconvolve(padded, _delay_w[::-1], mode="valid")[:T_fit]
        mu_funded[s] = np.maximum(mean_fr * conv, 0)
    mu_funded = np.minimum(mu_funded, obs[None, :])

    from model.priors import EFFECT_SCALE
    channel_scale = np.array([EFFECT_SCALE[ch] for ch in ALL_CHANNELS])
    channel_spend_mean = data.spend.values[burn_in:burn_in + T_fit].mean(axis=0)

    return MockPosterior(
        channel_names=ALL_CHANNELS,
        baseline=baseline,
        channel_beta=channel_beta,
        channel_k=channel_k,
        channel_effect=channel_effect,
        indirect_alpha=indirect_alpha,
        mu=mu,
        obs=obs,
        funded_obs=funded_obs,
        mu_funded=mu_funded,
        funding_rate_df=funding_rate_df,
        channel_scale=channel_scale,
        channel_spend_mean=channel_spend_mean,
    )


def load_inference(path: str | None = None):
    """Load the trained posterior. Returns None if no artifact is found.

    Resolution order:
      1. The full local artifact ``inference_results.nc`` (present after training).
      2. The thinned ``inference_results_dashboard.nc`` committed for deployment
         (Streamlit Cloud, where the 800MB+ full file can't be stored).
    """
    import arviz as az
    candidates = [path] if path else [
        "inference_results.nc",
        "inference_results_dashboard.nc",
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            return az.from_netcdf(cand)
    return None


def make_mock_posterior(
    n_samples: int = 200,
    T_fit: int = 1036,
    burn_in: int = 60,
) -> MockPosterior:
    """Generate plausible mock posterior samples for demo mode."""
    from model.priors import CHANNEL_PRIORS, ADSTOCK_PARAMS, INDIRECT_STRUCTURE
    from model.transforms import adstock_all_channels

    rng = np.random.default_rng(0)
    N_CH = len(ALL_CHANNELS)
    t = np.linspace(0, 1, T_fit)
    doy = (np.arange(T_fit) % 365) / 365

    # Baseline
    baseline = np.zeros((n_samples, T_fit))
    for s in range(n_samples):
        base = rng.normal(800, 50)
        trend = rng.uniform(0.1, 0.3)
        amp = rng.uniform(0.05, 0.15)
        noise = rng.normal(0, 0.02, T_fit)
        baseline[s] = base * (1 + trend * t + amp * np.sin(2 * np.pi * doy) + noise)
    baseline = np.maximum(baseline, 10)

    # Channel beta (time-varying ROI)
    channel_beta = np.zeros((n_samples, N_CH, T_fit))
    for c, ch in enumerate(ALL_CHANNELS):
        p = CHANNEL_PRIORS[ch]
        mean_roi = (p["roi_lb"] + p["roi_ub"]) / 2
        for s in range(n_samples):
            noise = rng.normal(0, 0.05, T_fit)
            channel_beta[s, c] = np.clip(
                mean_roi + 0.3 * np.sin(2 * np.pi * t + rng.uniform(0, 2 * np.pi)) + noise,
                p["roi_lb"], p["roi_ub"],
            )

    # Saturation k
    channel_k = np.zeros((n_samples, N_CH))
    for c, ch in enumerate(ALL_CHANNELS):
        k_prior = CHANNEL_PRIORS[ch]["saturation_k"]
        channel_k[:, c] = rng.lognormal(np.log(k_prior), 0.3, n_samples)

    # Channel effect from real adstocked spend
    data = load_dataset()
    spend_nat = data.spend.values  # (1096, 9)
    gen_idx = [ALL_CHANNELS.index(ch) for ch in GEN_CHANNELS]
    cap_idx = [ALL_CHANNELS.index(ch) for ch in CAP_CHANNELS]
    ads_gen = adstock_all_channels(
        spend_nat[burn_in:, :][:, gen_idx],
        [ADSTOCK_PARAMS[ch]["peak_day"] for ch in GEN_CHANNELS],
        [ADSTOCK_PARAMS[ch]["half_life"] for ch in GEN_CHANNELS],
    )
    ads_cap = adstock_all_channels(
        spend_nat[burn_in:, :][:, cap_idx],
        [ADSTOCK_PARAMS[ch]["peak_day"] for ch in CAP_CHANNELS],
        [ADSTOCK_PARAMS[ch]["half_life"] for ch in CAP_CHANNELS],
    )
    ads_all = np.concatenate([ads_gen, ads_cap], axis=1)  # (T_fit, 9)
    # Trim or pad to T_fit
    actual_T = min(ads_all.shape[0], T_fit)
    ads_all = ads_all[:actual_T]

    from model.priors import EFFECT_SCALE
    channel_scale = np.array([EFFECT_SCALE[ch] for ch in ALL_CHANNELS])
    channel_spend_mean = data.spend.values[burn_in:burn_in + T_fit].mean(axis=0)

    channel_effect = np.zeros((n_samples, N_CH, T_fit))
    for s in range(n_samples):
        for c in range(N_CH):
            k_c = channel_k[s, c]
            sat = ads_all[:actual_T, c] / (ads_all[:actual_T, c] + k_c)
            # effect = scale · beta · hill(spend, k)  (KPI units)
            channel_effect[s, c, :actual_T] = channel_scale[c] * channel_beta[s, c, :actual_T] * sat

    # Rescale baseline so mock mu is in the realistic KPI range (channels now
    # contribute KPI-magnitude effects; lift the organic floor to match).
    baseline = baseline * (data.account_creations.values[burn_in:burn_in + T_fit].mean()
                           / max(baseline.mean(), 1e-6)) * 0.4
    mu = baseline + channel_effect.sum(axis=1)
    mu = np.maximum(mu, 0)

    obs_full = data.account_creations.values[burn_in:].astype(float)
    obs = obs_full[:T_fit]

    indirect_alpha = {
        f"{g} → {c}": float(rng.uniform(0.08, 0.35))
        for g, c in INDIRECT_STRUCTURE
    }

    # ── Stage-2: funded accounts ──────────────────────────────────────
    funded_obs = data.funded_accounts.values[burn_in:burn_in + actual_T].astype(float)

    # Load true funding rates for display
    try:
        funding_rate_df = pd.read_csv(DATASET_DIR / "truth" / "true_funding_rates.csv")
    except Exception:
        funding_rate_df = pd.DataFrame(columns=["channel", "product", "funding_rate", "median_days_to_fund"])

    # Mock predicted funded accounts: global funding rate * lagged AC
    from scipy.signal import fftconvolve
    from scipy.stats import lognorm as _lognorm
    _delay_days = np.arange(1, 61, dtype=float)
    _delay_w = _lognorm.pdf(_delay_days, s=0.55, scale=14)
    _delay_w /= _delay_w.sum()

    # Channel-weighted mean funding rate from truth data
    if not funding_rate_df.empty:
        mean_fr = funding_rate_df["funding_rate"].mean()
    else:
        mean_fr = 0.42

    mu_funded = np.zeros((n_samples, actual_T))
    for s in range(n_samples):
        fr_s = rng.normal(mean_fr, 0.03)
        fr_s = float(np.clip(fr_s, 0.1, 0.9))
        # Convolve account creations with log-normal delay kernel
        padded = np.concatenate([np.zeros(60), obs])
        conv = fftconvolve(padded, _delay_w[::-1], mode="valid")[:actual_T]
        mu_funded[s] = np.maximum(fr_s * conv, 0)

    mu_funded = np.minimum(mu_funded, obs[None, :])  # funded ≤ created

    return MockPosterior(
        channel_names=ALL_CHANNELS,
        baseline=baseline,
        channel_beta=channel_beta,
        channel_k=channel_k,
        channel_effect=channel_effect,
        indirect_alpha=indirect_alpha,
        mu=mu,
        obs=obs,
        funded_obs=funded_obs,
        mu_funded=mu_funded,
        funding_rate_df=funding_rate_df,
        channel_scale=channel_scale,
        channel_spend_mean=channel_spend_mean,
    )

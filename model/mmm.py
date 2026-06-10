"""
Full MMM model assembly.

Combines: baseline + direct effects (gen channels) + indirect effects (cap channels)
          + promotions → NegativeBinomial likelihood for account creations.

Data is pre-processed (adstock applied to spend) before entering PyMC.
Burn-in: first 60 days excluded from likelihood.
"""

from __future__ import annotations
import numpy as np
import pymc as pm
import pytensor.tensor as pt

from data.loader import MMMData, GEN_CHANNELS, CAP_CHANNELS, ALL_CHANNELS
from model.transforms import negbin_adstock_weights, make_adstock_toeplitz
from model.baseline import build_baseline
from model.direct import build_direct_effects
from model.indirect import build_indirect_effects
from model.promotions import build_promotion_effect
from model.priors import CHANNEL_PRIORS, ADSTOCK_PARAMS, INDIRECT_STRUCTURE, MODEL_CONFIG, CPA_PRIORS, EFFECT_SCALE



def build_mmm(data: MMMData) -> tuple[pm.Model, dict]:
    """
    Assemble the full Stage-1 MMM PyMC model.

    Returns (model, coords) where coords is the ArviZ coordinate dict.
    """
    burn_in = MODEL_CONFIG["burn_in"]
    T = len(data.dates)
    T_fit = T - burn_in

    y = data.account_creations.values[burn_in:].astype(float)
    promo_indicators = data.promotions.values[burn_in:]
    promo_names = list(data.promotions.columns)

    # Raw (unadstocked) spend slices after burn-in
    spend_nat = data.spend.values  # (T_total, 9)
    gen_idx = [ALL_CHANNELS.index(ch) for ch in GEN_CHANNELS]
    cap_idx = [ALL_CHANNELS.index(ch) for ch in CAP_CHANNELS]
    raw_gen_fit = spend_nat[burn_in:, :][:, gen_idx]  # (T_fit, 6)
    raw_cap_fit = spend_nat[burn_in:, :][:, cap_idx]  # (T_fit, 3)

    # Day-of-year for locally-periodic GP
    doy_fit = data.dates[burn_in:].dayofyear.values  # (T_fit,)

    # Adstock params
    gen_peak_days  = [ADSTOCK_PARAMS[ch]["peak_day"]  for ch in GEN_CHANNELS]
    gen_half_lives = [ADSTOCK_PARAMS[ch]["half_life"] for ch in GEN_CHANNELS]
    cap_peak_days  = [ADSTOCK_PARAMS[ch]["peak_day"]  for ch in CAP_CHANNELS]
    cap_half_lives = [ADSTOCK_PARAMS[ch]["half_life"] for ch in CAP_CHANNELS]

    # Fixed per-channel effect scales (map β·hill into KPI magnitude)
    gen_scale = [EFFECT_SCALE[ch] for ch in GEN_CHANNELS]
    cap_scale = [EFFECT_SCALE[ch] for ch in CAP_CHANNELS]

    mean_ac = data.account_creations.values[burn_in:].mean()
    lb_org = MODEL_CONFIG["organic_share_lb"] * mean_ac
    ub_org = MODEL_CONFIG["organic_share_ub"] * mean_ac * 2.0

    t_fit = np.linspace(0.0, 1.0, T_fit)

    # Macro variables (post burn-in)
    macro_cols = ["consumer_confidence", "interest_rate"]
    macro_series_fit = data.macro[macro_cols].values[burn_in:].astype(float)

    indirect_struct = [
        (GEN_CHANNELS.index(g), CAP_CHANNELS.index(c), f"{g} → {c}")
        for g, c in INDIRECT_STRUCTURE
    ]

    coords = {"time": np.arange(T_fit)}

    with pm.Model(coords=coords) as model:

        baseline = build_baseline(
            "baseline",
            T=T_fit,
            lb=lb_org,
            ub=ub_org,
            t_index=t_fit,
            macro_series=macro_series_fit,
        )

        gen_k_priors = [CHANNEL_PRIORS[ch]["saturation_k"] for ch in GEN_CHANNELS]
        gen_roi_lb   = [CHANNEL_PRIORS[ch]["roi_lb"] for ch in GEN_CHANNELS]
        gen_roi_ub   = [CHANNEL_PRIORS[ch]["roi_ub"] for ch in GEN_CHANNELS]

        direct_total = build_direct_effects(
            "direct",
            raw_spend=raw_gen_fit,
            saturation_k_priors=gen_k_priors,
            roi_lb=gen_roi_lb,
            roi_ub=gen_roi_ub,
            peak_days=gen_peak_days,
            half_lives=gen_half_lives,
            channel_names=GEN_CHANNELS,
            doy=doy_fit,
            effect_scale=gen_scale,
        )

        # ── CPA soft priors ───────────────────────────────────────────
        for c_idx, ch in enumerate(GEN_CHANNELS):
            ch_name = ch.replace(" ", "_").lower()
            effect_var = f"direct_{ch_name}_effect"
            if effect_var in model.named_vars:
                ch_effect = model.named_vars[effect_var]  # (T_fit,)
                ch_spend  = pt.as_tensor_variable(raw_gen_fit[:, c_idx])
                mean_cpa  = pt.sum(ch_spend) / (pt.sum(ch_effect) + 1e-6)
                cpa_p = CPA_PRIORS[ch]
                cpa_center = (cpa_p["cpa_lb"] + cpa_p["cpa_ub"]) / 2
                cpa_sigma  = (cpa_p["cpa_ub"] - cpa_p["cpa_lb"]) / 4
                pm.Potential(
                    f"cpa_prior_{ch_name}",
                    pm.logp(pm.Normal.dist(mu=cpa_center, sigma=cpa_sigma), mean_cpa),
                )

        cap_k_priors = [CHANNEL_PRIORS[ch]["saturation_k"] for ch in CAP_CHANNELS]
        indirect_total = build_indirect_effects(
            "indirect",
            raw_gen_spend=raw_gen_fit,
            raw_cap_spend=raw_cap_fit,
            structure=indirect_struct,
            roi_lb=min(CHANNEL_PRIORS[ch]["roi_lb"] for ch in CAP_CHANNELS),
            roi_ub=max(CHANNEL_PRIORS[ch]["roi_ub"] for ch in CAP_CHANNELS),
            k_priors=cap_k_priors,
            peak_days_gen=gen_peak_days,
            half_lives_gen=gen_half_lives,
            peak_days_cap=cap_peak_days,
            half_lives_cap=cap_half_lives,
            effect_scale=cap_scale,
        )

        promo_effect = build_promotion_effect("promo", promo_indicators, promo_names)

        # ── Spike × channel interaction (multiplicative) ───────────────
        from model.promotions import build_spike_channel_interaction
        N_GEN = len(GEN_CHANNELS)
        promo_boost_gen = build_spike_channel_interaction(
            "promo_boost", T=T_fit, C=N_GEN,
            promo_indicators=promo_indicators, promo_names=promo_names,
        )  # (T_fit, N_GEN)
        # Average boost across gen channels → scalar-per-time multiplier on direct total
        mean_boost = pt.mean(promo_boost_gen, axis=1)  # (T_fit,)
        boosted_direct = pm.Deterministic("direct_boosted", direct_total * (1 + mean_boost))

        mu = pm.Deterministic("mu", baseline + boosted_direct + indirect_total + promo_effect)
        mu_safe = pm.math.maximum(mu, 1e-3)

        alpha_nb = pm.HalfNormal("alpha_nb", sigma=MODEL_CONFIG["nb_alpha_sigma"])
        obs = pm.NegativeBinomial("obs", mu=mu_safe, alpha=alpha_nb, observed=y)

        # ── Experiment calibration ────────────────────────────────────
        if data.experiments is not None and len(data.experiments) > 0:
            from calibration.experiments import ExperimentCalibration
            cal = ExperimentCalibration(data.experiments)
            exp_priors = cal.build_priors(data.dates, burn_in=burn_in)

            for ep in exp_priors:
                ch_name = ep.channel.replace(" ", "_").lower()
                var_name = f"direct_{ch_name}_beta"
                if var_name in model.named_vars:
                    beta_ch = model.named_vars[var_name]
                    window_mean_roi = pt.mean(beta_ch[ep.window_mask])
                    pm.Potential(
                        f"exp_{ep.experiment_id}_{ch_name}",
                        pm.logp(
                            pm.Normal.dist(mu=ep.roi_mu, sigma=ep.roi_sigma * 2),
                            window_mean_roi,
                        ),
                    )

    return model, coords

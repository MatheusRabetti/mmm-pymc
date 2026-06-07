"""
Hierarchical Geo × Product MMM.

Spec §17: Partial pooling across geographies and product lines.

Structure:
- Baseline: national trend + geo random effect + product random effect
- Channel ROI: national time-varying beta + geo-level deviation (partial pooling)
  beta_c_g_t = beta_c_nat_t * softplus(1 + delta_c_g)
  delta_c_g ~ Normal(0, sigma_pool)
- Saturation k: shared across geos per channel
- Likelihood: NegBinomial at (T, G, P) resolution
"""

from __future__ import annotations
import numpy as np
import pymc as pm
import pytensor.tensor as pt

from data.loader import HierarchicalMMMData, ALL_CHANNELS
from model.transforms import adstock_all_channels
from model.saturation import hill
from model.priors import CHANNEL_PRIORS, ADSTOCK_PARAMS, MODEL_CONFIG


def _adstock_gp(spend_gp: np.ndarray) -> np.ndarray:
    """Apply per-channel adstock to (T, G, P, C) spend → (T, G, P, C)."""
    T, G, P, C = spend_gp.shape
    result = np.zeros_like(spend_gp)
    peak_days  = [ADSTOCK_PARAMS[ch]["peak_day"]  for ch in ALL_CHANNELS]
    half_lives = [ADSTOCK_PARAMS[ch]["half_life"] for ch in ALL_CHANNELS]
    for g in range(G):
        for p in range(P):
            result[:, g, p, :] = adstock_all_channels(
                spend_gp[:, g, p, :], peak_days, half_lives
            )
    return result


def build_hierarchical_mmm(data: HierarchicalMMMData) -> pm.Model:
    """
    Build hierarchical MMM with geo × product partial pooling.

    The model has (T_fit × G × P) outcome observations.
    Returns a pm.Model ready for prior predictive sampling or NUTS.
    """
    T, G, P, C = data.spend_gp.shape
    t_norm = np.linspace(0.0, 1.0, T)

    ads_gp = _adstock_gp(data.spend_gp)  # (T, G, P, C)
    y = data.ac_gp.astype(float)          # (T, G, P)

    # Geo scaling factors (normalized)
    geo_scale = data.geo_population * data.geo_economic
    geo_scale = geo_scale / geo_scale.mean()
    log_geo_scale = np.log(geo_scale)     # (G,)

    # Organic demand bounds (per geo-product cell)
    mean_ac = float(y.mean())
    lb_ac = max(1.0, mean_ac * MODEL_CONFIG["organic_share_lb"])
    ub_ac = max(lb_ac + 1.0, mean_ac * MODEL_CONFIG["organic_share_ub"] * 2.0)

    with pm.Model() as model:

        # ── Baseline ──────────────────────────────────────────────────
        mu_nat  = pm.Normal("bl_mu_nat",   mu=0.0, sigma=1.5)
        trend   = pm.Normal("bl_trend",    mu=0.3, sigma=0.5)
        sigma_grw = pm.HalfNormal("bl_grw_sigma", sigma=0.5)
        grw_raw = pm.GaussianRandomWalk(
            "bl_grw_raw", sigma=sigma_grw, shape=T,
            init_dist=pm.Normal.dist(0, 1),
        )
        grw     = grw_raw - grw_raw.mean()  # mean-zero

        # Geo random effects
        sigma_geo = pm.HalfNormal("sigma_geo", sigma=0.5)
        geo_eff   = pm.Normal("geo_eff", mu=0.0, sigma=sigma_geo, shape=G)

        # Product random effects
        sigma_prod = pm.HalfNormal("sigma_prod", sigma=0.3)
        prod_eff   = pm.Normal("prod_eff", mu=0.0, sigma=sigma_prod, shape=P)

        # z_gp_t = mu_nat + trend*t + grw + geo_eff[g] + log_geo_scale[g] + prod_eff[p]
        z_nat  = mu_nat + trend * t_norm + grw          # (T,)
        z_geo  = z_nat[:, None] + geo_eff[None, :] + pt.as_tensor_variable(log_geo_scale)[None, :]  # (T, G)
        z_gp   = z_geo[:, :, None] + prod_eff[None, None, :]  # (T, G, P)

        baseline_gp = pm.Deterministic(
            "baseline_gp",
            lb_ac + (ub_ac - lb_ac) * pm.math.invlogit(z_gp),  # (T, G, P)
        )

        # ── Channel ROI with geo partial pooling ──────────────────────
        sigma_pool = pm.HalfNormal("sigma_pool", sigma=0.2)
        channel_effects = []

        for c_idx, ch in enumerate(ALL_CHANNELS):
            ch_name = ch.replace(" ", "_").lower()
            p_ch = CHANNEL_PRIORS[ch]

            # Saturation k — shared across geos
            k_c = pm.Lognormal(f"hier_{ch_name}_k",
                               mu=np.log(p_ch["saturation_k"]), sigma=0.5)

            # National time-varying beta (GRW, mean-zero)
            sigma_b = pm.HalfNormal(f"hier_{ch_name}_beta_sigma", sigma=0.3)
            grw_b   = pm.GaussianRandomWalk(
                f"hier_{ch_name}_beta_raw",
                sigma=sigma_b, shape=T,
                init_dist=pm.Normal.dist(0, 1),
            )
            grw_b_mz = grw_b - grw_b.mean()

            global_w = pm.Normal(f"hier_{ch_name}_beta_mu", mu=0.0, sigma=1.0)
            z_b      = global_w + grw_b_mz                          # (T,)
            beta_nat = p_ch["roi_lb"] + (p_ch["roi_ub"] - p_ch["roi_lb"]) * pm.math.invlogit(z_b)  # (T,)

            # Geo deviation — partial pooling
            delta_geo = pm.Normal(f"hier_{ch_name}_delta_geo",
                                   mu=0.0, sigma=sigma_pool, shape=G)  # (G,)

            # Effective beta per geo: (T, G)
            beta_geo = beta_nat[:, None] * pt.softplus(1.0 + delta_geo[None, :])

            # Adstocked spend for this channel: (T, G, P)
            spend_c = pt.as_tensor_variable(ads_gp[:, :, :, c_idx])  # (T, G, P)

            # Hill saturation: (T, G, P)  — beta_geo broadcast over P dim
            effect_c = beta_geo[:, :, None] * hill(spend_c, k_c)

            channel_effects.append(effect_c)

        # Sum over channels → (T, G, P)
        total_ch = pt.stack(channel_effects, axis=0).sum(axis=0)

        mu_gp  = pm.Deterministic("mu_gp", baseline_gp + total_ch)
        mu_safe = pm.math.maximum(mu_gp, 1e-3)

        alpha_nb = pm.HalfNormal("hier_alpha_nb", sigma=20.0)
        pm.NegativeBinomial("hier_obs", mu=mu_safe, alpha=alpha_nb, observed=y)

    return model

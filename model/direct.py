"""
Direct marketing effect model.

Correct pipeline (adstock applied to the saturated effect):
  adstocked_effect_c_t = Σ_{lag} w_c[lag] · β_c,(t−lag) · hill(spend_c,(t−lag), k_c)

Implemented as: W_c @ (beta_c ⊙ hill(spend_c, k_c))
where W_c is the pre-computed (T, T) Toeplitz adstock matrix for channel c.
"""

from __future__ import annotations
import numpy as np
import pymc as pm
import pytensor.tensor as pt

from model.saturation import hill
from model.gp import dynamic_parameter
from model.transforms import negbin_adstock_weights, make_adstock_toeplitz


def build_direct_effects(
    name: str,
    raw_spend: np.ndarray,
    saturation_k_priors: list[float],
    roi_lb: list[float],
    roi_ub: list[float],
    peak_days: list[int],
    half_lives: list[float],
    channel_names: list[str] | None = None,
    sigma_prior: float = 0.4,
    dynamic_saturation: bool = False,
    log_scale: bool = False,
    doy: np.ndarray | None = None,
    effect_scale: list[float] | None = None,
) -> pt.TensorVariable:
    """
    Build direct channel effects with correct adstock ordering.

    Pipeline per channel c:
      raw_effect_c_t = scale_c · β_c_t · hill(spend_c_t, k_c)
      adstocked_effect_c = W_c @ raw_effect_c   (Toeplitz matrix multiply)

    Args:
        name: variable prefix
        raw_spend: (T, C) numpy — daily raw spend (NOT pre-adstocked)
        saturation_k_priors: list of C saturation half-points ($)
        roi_lb: list of C lower bounds for beta (linear or log scale)
        roi_ub: list of C upper bounds for beta
        peak_days: list of C adstock peak days
        half_lives: list of C adstock half-lives (days)
        channel_names: optional channel labels
        sigma_prior: GP drift scale
        dynamic_saturation: if True, k_c is time-varying
        log_scale: if True, apply exp() to beta (lb/ub in log space)
        doy: (T,) day-of-year — enables locally-periodic GP when provided
        effect_scale: optional list of C fixed scale factors mapping β·hill
                      into KPI units. Defaults to 1.0 per channel (β is the
                      full per-channel contribution). Keeps β interpretable
                      as ROI when set to the channel's magnitude.
    """
    T, C = raw_spend.shape

    if channel_names is None:
        channel_names = [f"ch{c}" for c in range(C)]
    if effect_scale is None:
        effect_scale = [1.0] * C

    effects = []
    for c, ch in enumerate(channel_names):
        ch_name = ch.replace(" ", "_").lower()

        w_c = negbin_adstock_weights(peak_days[c], half_lives[c])
        W_c = make_adstock_toeplitz(T, w_c)  # (T, T) numpy constant

        k_prior_log = np.log(saturation_k_priors[c])
        k_base = pm.Lognormal(f"{name}_{ch_name}_k", mu=k_prior_log, sigma=0.5)

        if dynamic_saturation:
            k_mult = dynamic_parameter(
                f"{name}_{ch_name}_k_mult", T=T, lb=0.3, ub=3.0, sigma_prior=0.2
            )
            k_c = k_base * k_mult
        else:
            k_c = k_base

        beta_c = dynamic_parameter(
            name=f"{name}_{ch_name}_beta",
            T=T, lb=roi_lb[c], ub=roi_ub[c],
            sigma_prior=sigma_prior,
            doy=doy,
            use_locally_periodic=(doy is not None),
            log_scale=log_scale,
        )

        spend_c = pt.as_tensor_variable(raw_spend[:, c])
        raw_effect_c = effect_scale[c] * beta_c * hill(spend_c, k_c)  # (T,)

        adstocked_c = pm.Deterministic(
            f"{name}_{ch_name}_effect",
            pt.dot(pt.as_tensor_variable(W_c), raw_effect_c)
        )
        effects.append(adstocked_c)

    total = pm.Deterministic(f"{name}_total", pt.stack(effects, axis=0).sum(axis=0))
    return total

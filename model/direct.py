"""
Direct marketing effect model.

For each channel c:
  effect_c,t = beta_c,t * hill(adstocked_spend_c,t, k_c[,t])

beta_c,t is a time-varying ROI via dynamic_parameter().
k_c is a scalar (static) or (T,) time-varying saturation threshold.
"""

from __future__ import annotations
import numpy as np
import pymc as pm
import pytensor.tensor as pt
from model.saturation import hill
from model.gp import dynamic_parameter


def build_direct_effects(
    name: str,
    adstocked_spend: np.ndarray,
    saturation_k_priors: list[float],
    roi_lb: list[float],
    roi_ub: list[float],
    channel_names: list[str] | None = None,
    sigma_prior: float = 0.4,
    dynamic_saturation: bool = False,
    log_scale: bool = False,
    doy: np.ndarray | None = None,
) -> pt.TensorVariable:
    """
    Build direct channel effect components for all channels.

    Args:
        name: variable prefix
        adstocked_spend: (T, C) numpy array — pre-computed adstocked spend
        saturation_k_priors: list of C prior means for saturation threshold k_c
        roi_lb: list of C lower bounds for time-varying ROI
        roi_ub: list of C upper bounds for time-varying ROI
        channel_names: optional list of channel labels for variable naming
        sigma_prior: GP drift scale
        dynamic_saturation: if True, k_c becomes a time-varying (T,) tensor
                            via a bounded dynamic_parameter multiplier [0.3, 3.0]

    Returns:
        pt.TensorVariable (T,) — total direct effect across all channels
    """
    T, C = adstocked_spend.shape

    if channel_names is None:
        channel_names = [f"ch{c}" for c in range(C)]

    effects = []
    for c, ch in enumerate(channel_names):
        ch_name = ch.replace(" ", "_").lower()

        k_prior_log = np.log(saturation_k_priors[c])
        k_base = pm.Lognormal(f"{name}_{ch_name}_k", mu=k_prior_log, sigma=0.5)

        if dynamic_saturation:
            # Time-varying multiplier bounded in [0.3, 3.0]
            k_mult = dynamic_parameter(
                name=f"{name}_{ch_name}_k_mult",
                T=T,
                lb=0.3,
                ub=3.0,
                sigma_prior=0.2,
            )
            k_c = k_base * k_mult  # (T,) element-wise
        else:
            k_c = k_base  # scalar

        beta_c = dynamic_parameter(
            name=f"{name}_{ch_name}_beta",
            T=T,
            lb=roi_lb[c],
            ub=roi_ub[c],
            sigma_prior=sigma_prior,
            doy=doy,
            use_locally_periodic=(doy is not None),
            log_scale=log_scale,
        )

        spend_c = pt.as_tensor_variable(adstocked_spend[:, c])
        effect_c = pm.Deterministic(f"{name}_{ch_name}_effect", beta_c * hill(spend_c, k_c))
        effects.append(effect_c)

    total = pm.Deterministic(f"{name}_total", pt.stack(effects, axis=0).sum(axis=0))
    return total

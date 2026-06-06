"""
Promotion / spike effect model.

Each promotion group gets a shared magnitude parameter.
effect_t = sum_p(magnitude_p * indicator_p,t)
"""

from __future__ import annotations
import numpy as np
import pymc as pm
import pytensor.tensor as pt


def build_promotion_effect(
    name: str,
    promo_indicators: np.ndarray,
    promo_names: list[str],
) -> pt.TensorVariable:
    """
    Build additive promotion effects.

    Args:
        name: variable prefix
        promo_indicators: (T, P) binary array — 1 when promotion p is active at time t
        promo_names: list of P promotion names

    Returns:
        (T,) promotion effect tensor (additive, in account-creation units)
    """
    T, P = promo_indicators.shape

    effects = []
    for p, promo in enumerate(promo_names):
        promo_clean = promo.replace(" ", "_").lower()
        magnitude = pm.HalfNormal(f"{name}_{promo_clean}_magnitude", sigma=50.0)
        indicator = pt.as_tensor_variable(promo_indicators[:, p])
        effects.append(magnitude * indicator)

    total = pm.Deterministic(f"{name}_effect", pt.stack(effects, axis=0).sum(axis=0))
    return total

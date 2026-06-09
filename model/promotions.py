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


def _build_al_influence_matrix(
    T: int,
    promo_events: dict[str, list[tuple[int, int]]],
    promo_names: list[str],
    pre_days: int = 7,
    post_days: int = 14,
    rise_half: float = 3.0,
    fall_half: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pre-compute AL temporal influence matrices for each promotion group."""
    P = len(promo_names)
    during_pre = np.zeros((T, P))
    post_mat   = np.zeros((T, P))

    for p_idx, group in enumerate(promo_names):
        if group not in promo_events:
            continue
        for (t_start, t_end) in promo_events[group]:
            t_start = max(0, t_start)
            t_end   = min(T - 1, t_end)

            # During: flat at 1.0
            during_pre[t_start:t_end + 1, p_idx] = 1.0

            # Pre-event rise
            for lag in range(1, pre_days + 1):
                t = t_start - lag
                if 0 <= t < T:
                    during_pre[t, p_idx] = max(
                        during_pre[t, p_idx],
                        np.exp(-lag / rise_half),
                    )

            # Post-event decay (pull-back)
            for lead in range(1, post_days + 1):
                t = t_end + lead
                if 0 <= t < T:
                    post_mat[t, p_idx] = max(
                        post_mat[t, p_idx],
                        np.exp(-lead / fall_half),
                    )

    return during_pre, post_mat


def build_promotion_effect_al(
    name: str,
    T: int,
    promo_events: dict[str, list[tuple[int, int]]],
    promo_names: list[str],
    pre_days: int = 7,
    post_days: int = 14,
    rise_half: float = 3.0,
    fall_half: float = 5.0,
) -> pt.TensorVariable:
    """
    Asymmetric Laplace spike model for promotions.

    Captures pre-event demand build-up, peak during event, and post-event pull-back.

    Args:
        name: variable prefix
        T: total time steps
        promo_events: dict mapping group name → list of (start_day, end_day) tuples
        promo_names: ordered list of promotion group names
        pre_days: number of days before event to model rise
        post_days: number of days after event to model pull-back
        rise_half: exponential half-life (days) for pre-event rise
        fall_half: exponential half-life (days) for post-event decay
    """
    during_pre, post_mat = _build_al_influence_matrix(
        T, promo_events, promo_names, pre_days, post_days, rise_half, fall_half
    )

    P = len(promo_names)
    pos_effects = []
    neg_effects = []

    for p, group in enumerate(promo_names):
        group_clean = group.replace(" ", "_").lower()

        magnitude    = pm.HalfNormal(f"{name}_{group_clean}_magnitude",    sigma=50.0)
        pullback_frac = pm.Beta(f"{name}_{group_clean}_pullback", alpha=2.0, beta=5.0)

        dp_col = pt.as_tensor_variable(during_pre[:, p])
        pm_col = pt.as_tensor_variable(post_mat[:, p])

        pos_effects.append(magnitude * dp_col)
        neg_effects.append(-pullback_frac * magnitude * pm_col)

    pos_total = pt.stack(pos_effects, axis=0).sum(axis=0)
    neg_total = pt.stack(neg_effects, axis=0).sum(axis=0)

    total = pm.Deterministic(f"{name}_al_effect", pos_total + neg_total)
    return total


def build_spike_channel_interaction(
    name: str,
    T: int,
    C: int,
    promo_indicators: np.ndarray,
    promo_names: list[str],
) -> pt.TensorVariable:
    """
    Multiplicative spike × channel interaction.

    Returns (T, C) tensor of promotional effectiveness boosts.
    Multiply channel beta/effect by (1 + boost) to amplify ROI during promotions.

    delta_c_p ~ HalfNormal(sigma=0.1) per channel × promotion group.
    boost_t_c = Σ_p delta_c_p · indicator_p_t

    Small prior sigma (0.1) ⇒ modest, data-driven boost.
    """
    _, P = promo_indicators.shape
    indicators_tensor = pt.as_tensor_variable(promo_indicators.astype("float64"))  # (T, P)
    delta = pm.HalfNormal(f"{name}_delta", sigma=0.1, shape=(C, P))                # (C, P)
    # boost_t_c = Σ_p indicator_t_p · delta_c_p  ⇒  (T, P) @ (P, C) = (T, C)
    boost = pm.Deterministic(name, pt.dot(indicators_tensor, delta.T))
    return boost

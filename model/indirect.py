"""
Indirect effects model — demand generation inducing demand capture channel spend.

For each capture channel l:
  induced_spend_l,t = sum_c(alpha_c,l * gen_adstocked_c,t)
  effect_l,t = beta_l,t * hill(cap_adstocked_l,t + induced_spend_l,t, k_l)

alpha_c,l is the influence coefficient (how much gen channel c induces cap channel l).
"""

from __future__ import annotations
import numpy as np
import pymc as pm
import pytensor.tensor as pt
from model.saturation import hill
from model.gp import dynamic_parameter


def build_indirect_effects(
    name: str,
    gen_adstocked: np.ndarray,
    cap_adstocked: np.ndarray,
    structure: list[tuple[int, int, str]],
    roi_lb: float,
    roi_ub: float,
    k_priors: list[float],
    sigma_prior: float = 0.3,
) -> pt.TensorVariable:
    """
    Build indirect (capture channel) effects.

    Args:
        name: variable prefix
        gen_adstocked: (T, N_GEN) adstocked generation spend
        cap_adstocked: (T, N_CAP) adstocked capture spend (baseline portion)
        structure: list of (gen_idx, cap_idx, label) tuples defining indirect links
        roi_lb/roi_ub: bounds for capture channel beta
        k_priors: list of N_CAP saturation thresholds for capture channels
        sigma_prior: GP drift scale

    Returns:
        (T,) total indirect effect across all capture channels
    """
    T, N_GEN = gen_adstocked.shape
    N_CAP = cap_adstocked.shape[1]

    induced_spend = [pt.zeros(T) for _ in range(N_CAP)]
    for gen_idx, cap_idx, label in structure:
        label_clean = label.replace(" ", "_").replace("→", "to").lower()
        alpha = pm.Beta(f"{name}_alpha_{label_clean}", alpha=2.0, beta=8.0)
        gen_contrib = alpha * pt.as_tensor_variable(gen_adstocked[:, gen_idx])
        induced_spend[cap_idx] = induced_spend[cap_idx] + gen_contrib

    effects = []
    for l in range(N_CAP):
        k_l = pm.Lognormal(f"{name}_cap{l}_k", mu=np.log(k_priors[l]), sigma=0.4)
        beta_l = dynamic_parameter(
            name=f"{name}_cap{l}_beta",
            T=T,
            lb=roi_lb,
            ub=roi_ub,
            sigma_prior=sigma_prior,
        )
        effective_spend = pt.as_tensor_variable(cap_adstocked[:, l]) + induced_spend[l]
        effect_l = pm.Deterministic(f"{name}_cap{l}_effect", beta_l * hill(effective_spend, k_l))
        effects.append(effect_l)

    total = pm.Deterministic(f"{name}_total", pt.stack(effects, axis=0).sum(axis=0))
    return total

"""
Indirect effects model — demand generation inducing demand capture channel spend.

For each capture channel l:
  induced_l_t = Σ_c  alpha_c_l · (W_gen_c @ raw_gen_spend_c)
  capture_effect_l = W_cap_l @ (beta_l_t · hill_cap(raw_cap_spend_l + induced_l, k_l))
"""

from __future__ import annotations
import numpy as np
import pymc as pm
import pytensor.tensor as pt

from model.saturation import hill
from model.gp import dynamic_parameter
from model.transforms import negbin_adstock_weights, make_adstock_toeplitz


def build_indirect_effects(
    name: str,
    raw_gen_spend: np.ndarray,
    raw_cap_spend: np.ndarray,
    structure: list[tuple[int, int, str]],
    roi_lb: float,
    roi_ub: float,
    k_priors: list[float],
    peak_days_gen: list[int],
    half_lives_gen: list[float],
    peak_days_cap: list[int],
    half_lives_cap: list[float],
    sigma_prior: float = 0.3,
    effect_scale: list[float] | None = None,
) -> pt.TensorVariable:
    """
    Build indirect (capture channel) effects with correct adstock ordering.

    Args:
        name: variable prefix
        raw_gen_spend: (T, N_GEN) raw generation channel spend
        raw_cap_spend: (T, N_CAP) raw capture channel spend
        structure: list of (gen_idx, cap_idx, label) tuples
        roi_lb/roi_ub: capture channel beta bounds
        k_priors: list of N_CAP saturation thresholds for capture channels
        peak_days_gen/half_lives_gen: adstock params for gen channels
        peak_days_cap/half_lives_cap: adstock params for capture channels
        sigma_prior: GP drift scale
        effect_scale: optional list of N_CAP fixed scale factors mapping
                      β·hill into KPI units. Defaults to 1.0 per channel.
    """
    T, N_GEN = raw_gen_spend.shape
    N_CAP = raw_cap_spend.shape[1]
    if effect_scale is None:
        effect_scale = [1.0] * N_CAP

    W_gen = [make_adstock_toeplitz(T, negbin_adstock_weights(peak_days_gen[g], half_lives_gen[g]))
             for g in range(N_GEN)]
    W_cap = [make_adstock_toeplitz(T, negbin_adstock_weights(peak_days_cap[l], half_lives_cap[l]))
             for l in range(N_CAP)]

    induced = [pt.zeros(T) for _ in range(N_CAP)]
    for gen_idx, cap_idx, label in structure:
        label_clean = label.replace(" ", "_").replace("→", "to").lower()
        alpha = pm.Beta(f"{name}_alpha_{label_clean}", alpha=2.0, beta=8.0)
        gen_spend_c = pt.as_tensor_variable(raw_gen_spend[:, gen_idx])
        gen_adstocked_c = pt.dot(pt.as_tensor_variable(W_gen[gen_idx]), gen_spend_c)
        induced[cap_idx] = induced[cap_idx] + alpha * gen_adstocked_c

    effects = []
    for l in range(N_CAP):
        k_l = pm.Lognormal(f"{name}_cap{l}_k", mu=np.log(k_priors[l]), sigma=0.4)
        beta_l = dynamic_parameter(
            name=f"{name}_cap{l}_beta", T=T, lb=roi_lb, ub=roi_ub, sigma_prior=sigma_prior
        )
        effective_spend = pt.as_tensor_variable(raw_cap_spend[:, l]) + induced[l]
        raw_effect_l = effect_scale[l] * beta_l * hill(effective_spend, k_l)
        adstocked_l = pm.Deterministic(
            f"{name}_cap{l}_effect",
            pt.dot(pt.as_tensor_variable(W_cap[l]), raw_effect_l)
        )
        effects.append(adstocked_l)

    total = pm.Deterministic(f"{name}_total", pt.stack(effects, axis=0).sum(axis=0))
    return total

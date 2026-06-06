"""
Multi-stage model: Stage 2 — Funded Account conversion.

We model funded accounts as a delayed conversion of account creations:
  funded_t = sum_{d>=1} AC_{t-d} * funding_rate * lognormal_pdf(d; mu_log, sigma_log)

The delay kernel is pre-computed at prior mean values for tractability.
"""

from __future__ import annotations
import numpy as np
import pymc as pm
import pytensor.tensor as pt
from scipy import stats

from data.loader import MMMData
from model.priors import MODEL_CONFIG


def _build_delay_weights(mu_log: float, sigma_log: float, max_lag: int = 60) -> np.ndarray:
    """Fixed log-normal delay weights for pre-computation."""
    days = np.arange(1, max_lag + 1, dtype=float)
    w = stats.lognorm.pdf(days, s=sigma_log, scale=np.exp(mu_log))
    return w / w.sum()


def build_funded_model(data: MMMData, burn_in: int = 60) -> pm.Model:
    """
    Build Stage-2 model: funded accounts from account creations.

    Model:
      funding_rate ~ Beta(3, 3)
      expected_funded_t = funding_rate * sum_d AC_{t-d} * lognormal_weight(d)
      funded_t ~ NegativeBinomial(mu=expected_funded_t, alpha)
    """
    T = len(data.dates)
    max_lag = 60

    ac_full = data.account_creations.values.astype(float)
    funded_obs = data.funded_accounts.values[burn_in:].astype(float)
    T_fit = T - burn_in

    with pm.Model() as model:
        funding_rate = pm.Beta("funding_rate", alpha=3.0, beta=3.0)

        delay_w = _build_delay_weights(np.log(14), 0.5, max_lag)

        conv_ac = np.zeros(T_fit)
        for d_idx, w in enumerate(delay_w):
            lag = d_idx + 1
            start_src = burn_in - lag
            if start_src < 0:
                start_src = 0
                start_dst = lag - burn_in
            else:
                start_dst = 0
            length = T_fit - start_dst
            conv_ac[start_dst:] += w * ac_full[start_src: start_src + length]

        expected_created = pt.as_tensor_variable(conv_ac)
        mu_funded = pm.Deterministic("mu_funded", funding_rate * expected_created)
        mu_safe   = pm.math.maximum(mu_funded, 0.1)

        alpha_nb = pm.HalfNormal("funded_alpha_nb", sigma=20.0)
        funded_obs_var = pm.NegativeBinomial(
            "funded_obs", mu=mu_safe, alpha=alpha_nb, observed=funded_obs
        )

    return model

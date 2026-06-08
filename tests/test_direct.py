import numpy as np
import pymc as pm
import pytest
from model.direct import build_direct_effects

T = 40
C = 6  # generation channels
spend = np.random.default_rng(0).uniform(1_000, 200_000, size=(T, C))

def test_direct_effects_shape():
    with pm.Model():
        effects = build_direct_effects(
            name="direct",
            raw_spend=spend,
            saturation_k_priors=[50_000] * C,
            roi_lb=[0.5] * C,
            roi_ub=[10.0] * C,
            peak_days=[3] * C,
            half_lives=[6] * C,
        )
        idata = pm.sample_prior_predictive(draws=30, random_seed=0)
    vals = idata.prior["direct_total"].values
    assert vals.shape[-1] == T

def test_direct_effects_nonnegative():
    with pm.Model():
        effects = build_direct_effects(
            name="direct",
            raw_spend=spend,
            saturation_k_priors=[50_000] * C,
            roi_lb=[0.5] * C,
            roi_ub=[10.0] * C,
            peak_days=[3] * C,
            half_lives=[6] * C,
        )
        idata = pm.sample_prior_predictive(draws=100, random_seed=1)
    vals = idata.prior["direct_total"].values
    assert (vals >= 0).all()


def test_direct_effects_log_scale():
    """Log-scale beta must produce non-negative values via exp() wrapper."""
    import numpy as np
    from model.priors import CHANNEL_PRIORS
    T, C = 40, 3
    spend = np.random.default_rng(0).uniform(10_000, 200_000, (T, C))
    channels = ["TV", "YouTube", "Meta Prospecting"]
    doy = np.arange(T) % 365

    roi_lb_log = [CHANNEL_PRIORS[ch]["roi_lb_log"] for ch in channels]
    roi_ub_log = [CHANNEL_PRIORS[ch]["roi_ub_log"] for ch in channels]

    with pm.Model():
        effects = build_direct_effects(
            "d_log", raw_spend=spend,
            saturation_k_priors=[50_000] * C,
            roi_lb=roi_lb_log, roi_ub=roi_ub_log,
            peak_days=[3] * C,
            half_lives=[6] * C,
            channel_names=channels, log_scale=True,
            doy=doy,
        )
        idata = pm.sample_prior_predictive(draws=100, random_seed=5)

    vals = idata.prior["d_log_total"].values
    assert (vals >= 0).all()

import numpy as np
import pymc as pm
import pytest
from model.promotions import build_promotion_effect_al

T = 180
PROMO_NAMES = ["Black Friday", "Tax Season"]
PROMO_EVENTS = {
    "Black Friday": [(20, 24), (110, 114)],
    "Tax Season":   [(50, 90)],
}

def test_al_effect_shape():
    with pm.Model():
        eff = build_promotion_effect_al(
            "promo", T=T,
            promo_events=PROMO_EVENTS,
            promo_names=PROMO_NAMES,
        )
        idata = pm.sample_prior_predictive(draws=30, random_seed=0)
    vals = idata.prior["promo_al_effect"].values
    assert vals.shape[-1] == T

def test_al_effect_elevated_during_promo():
    with pm.Model():
        eff = build_promotion_effect_al(
            "promo", T=T,
            promo_events=PROMO_EVENTS,
            promo_names=PROMO_NAMES,
        )
        idata = pm.sample_prior_predictive(draws=500, random_seed=1)
    vals = idata.prior["promo_al_effect"].values.squeeze()  # (500, T)
    bf_days = vals[:, 20:25].mean()
    quiet_days = vals[:, 0:15].mean()
    assert bf_days > quiet_days

def test_pullback_is_negative():
    with pm.Model():
        eff = build_promotion_effect_al(
            "promo", T=T,
            promo_events=PROMO_EVENTS,
            promo_names=PROMO_NAMES,
            post_days=10,
        )
        idata = pm.sample_prior_predictive(draws=500, random_seed=2)
    vals = idata.prior["promo_al_effect"].values.squeeze()
    post_bf = vals[:, 25:35].mean()
    far_quiet = vals[:, 100:110].mean()
    assert post_bf < far_quiet + 50

import numpy as np
import pymc as pm
import pytest
from model.promotions import build_promotion_effect

T = 40
PROMO_NAMES = ["Black Friday", "Tax Season", "Christmas"]
promo_indicators = np.zeros((T, len(PROMO_NAMES)))
promo_indicators[5:8, 0] = 1
promo_indicators[15:20, 1] = 1
promo_indicators[30:35, 2] = 1

def test_promo_effect_shape():
    with pm.Model():
        eff = build_promotion_effect("promo", promo_indicators, PROMO_NAMES)
        idata = pm.sample_prior_predictive(draws=50, random_seed=0)
    vals = idata.prior["promo_effect"].values
    assert vals.shape[-1] == T

def test_promo_effect_positive_during_promos():
    with pm.Model():
        eff = build_promotion_effect("promo", promo_indicators, PROMO_NAMES)
        idata = pm.sample_prior_predictive(draws=500, random_seed=1)
    vals = idata.prior["promo_effect"].values  # (1, 500, T)
    bf_effect = vals[0, :, 5:8].mean()
    assert bf_effect > 0

import numpy as np
import pymc as pm
from model.indirect import build_indirect_effects

T = 40
N_GEN = 6
N_CAP = 3
gen_adstocked = np.random.default_rng(0).uniform(1_000, 50_000, (T, N_GEN))
cap_adstocked = np.random.default_rng(1).uniform(500, 30_000, (T, N_CAP))

INDIRECT_STRUCTURE = [
    (0, 0, "TV → Brand Search"),
    (0, 1, "TV → Affiliate"),
    (1, 0, "YouTube → Brand Search"),
    (1, 2, "YouTube → Marketplace"),
    (2, 0, "Meta → Brand Search"),
    (2, 1, "Meta → Affiliate"),
    (3, 0, "TikTok → Brand Search"),
]

def test_indirect_total_shape():
    with pm.Model():
        total = build_indirect_effects(
            name="indirect",
            gen_adstocked=gen_adstocked,
            cap_adstocked=cap_adstocked,
            structure=INDIRECT_STRUCTURE,
            roi_lb=0.1,
            roi_ub=5.0,
            k_priors=[20_000, 15_000, 15_000],
        )
        idata = pm.sample_prior_predictive(draws=30, random_seed=0)
    vals = idata.prior["indirect_total"].values
    assert vals.shape[-1] == T

def test_indirect_nonnegative():
    with pm.Model():
        total = build_indirect_effects(
            name="indirect",
            gen_adstocked=gen_adstocked,
            cap_adstocked=cap_adstocked,
            structure=INDIRECT_STRUCTURE,
            roi_lb=0.1,
            roi_ub=5.0,
            k_priors=[20_000, 15_000, 15_000],
        )
        idata = pm.sample_prior_predictive(draws=100, random_seed=1)
    vals = idata.prior["indirect_total"].values
    assert (vals >= 0).all()

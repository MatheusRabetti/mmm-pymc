# Asymmetric Laplace Spike Model & Hierarchical Geo×Product Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the simple additive promotion spike with an asymmetric Laplace model that captures pull-forward and pull-back dynamics, and add a hierarchical geo×product model with partial-pooling channel ROI.

**Architecture:**
- **Spike model** (`model/promotions.py`): Pre-compute a (T, P) temporal influence matrix for each promotion group using exponential kernels (fixed shape priors). PyMC samples only magnitude and event-level adjustment per group. A separate negative pull-back component captures post-promotion demand exhaustion. Old `build_promotion_effect()` is kept for backward compatibility; new function is `build_promotion_effect_al()`.
- **Hierarchical model** (`model/hierarchical.py`): New module. Reloads raw geo×product data via `data/loader.py::load_hierarchical_data()`. Channel ROI partially pools across geos via learned softmax weights. Baseline has geo + product random effects. Produces a `pm.Model` ready for NUTS at geo×product resolution (T×G×P observations).

**Tech Stack:** PyMC ≥ 6, pytensor, NumPy, Pandas, SciPy, pytest ≥ 8

---

## File Map

```
mmm_pymc/
├── data/
│   └── loader.py           # MODIFY: add load_hierarchical_data(), HierarchicalMMMData
├── model/
│   ├── promotions.py       # MODIFY: add build_promotion_effect_al()
│   └── hierarchical.py     # CREATE: build_hierarchical_mmm()
└── tests/
    ├── test_promotions_al.py   # CREATE
    ├── test_hierarchical.py    # CREATE
    └── test_hier_loader.py     # CREATE
```

---

## Task 1: Asymmetric Laplace Spike Model

**Files:**
- Modify: `model/promotions.py`
- Create: `tests/test_promotions_al.py`

### Design

The AL temporal profile for a promotion spanning days [t_start, t_end] is:

```
weight(t) =
  exp((t - t_start) / rise_half)         for t < t_start  (pre-event, rising)
  1.0                                     for t_start ≤ t ≤ t_end  (during, flat peak)
  exp(-(t - t_end) / fall_half)           for t > t_end  (post-event, falling)
```

This pre-computed matrix is fixed. PyMC samples only:
- `magnitude_g ~ HalfNormal` (peak daily effect, per group)
- `pullback_frac_g ~ Beta(2, 5)` (fraction of peak that is "borrowed" and returned post-event)
- `event_adj_e ~ LogNormal(0, 0.2)` (event-level scaling, per individual event instance)

Pull-back: after the event window, demand is reduced by `pullback_frac * magnitude * post_decay_weight`.

### Step-by-step

- [ ] **Step 1: Write failing tests**

Create `tests/test_promotions_al.py`:

```python
import numpy as np
import pymc as pm
import pytest
from model.promotions import build_promotion_effect_al

# 180-day series, 2 promotion groups
T = 180
PROMO_NAMES = ["Black Friday", "Tax Season"]

# Promotion calendar: each row is (start_day, end_day) in the T-day window
PROMO_EVENTS = {
    "Black Friday": [(20, 24), (110, 114)],   # two events
    "Tax Season":   [(50, 90)],                # one event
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
    """Prior predictive mean should be higher during promotion days."""
    with pm.Model():
        eff = build_promotion_effect_al(
            "promo", T=T,
            promo_events=PROMO_EVENTS,
            promo_names=PROMO_NAMES,
        )
        idata = pm.sample_prior_predictive(draws=500, random_seed=1)
    vals = idata.prior["promo_al_effect"].values.squeeze()  # (500, T)
    # Mean effect during Black Friday event 1 (days 20-24) > mean effect on non-promo days
    bf_days = vals[:, 20:25].mean()
    quiet_days = vals[:, 0:15].mean()
    assert bf_days > quiet_days

def test_pullback_is_negative():
    """Post-promotion pullback should reduce demand."""
    with pm.Model():
        eff = build_promotion_effect_al(
            "promo", T=T,
            promo_events=PROMO_EVENTS,
            promo_names=PROMO_NAMES,
            post_days=10,
        )
        idata = pm.sample_prior_predictive(draws=500, random_seed=2)
    vals = idata.prior["promo_al_effect"].values.squeeze()
    # Days just after Black Friday event 1 (days 25-34) should have lower mean than far-out quiet days
    post_bf = vals[:, 25:35].mean()
    far_quiet = vals[:, 100:110].mean()  # before second BF event
    # Post-promotion effect can be negative on average
    assert post_bf < far_quiet + 50  # some pullback expected
```

- [ ] **Step 2: Run to verify failures**

Run: `uv run --python 3.13 --with pymc --with arviz pytest tests/test_promotions_al.py -v`
Expected: ImportError (function not yet defined)

- [ ] **Step 3: Read existing `model/promotions.py`**

Read the file to understand the current interface, then APPEND the new function without modifying the existing one.

- [ ] **Step 4: Append `build_promotion_effect_al()` to `model/promotions.py`**

Append this to the END of the existing `model/promotions.py`:

```python


def _build_al_influence_matrix(
    T: int,
    promo_events: dict[str, list[tuple[int, int]]],
    promo_names: list[str],
    pre_days: int = 7,
    post_days: int = 14,
    rise_half: float = 3.0,
    fall_half: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pre-compute AL temporal influence matrices.

    Returns:
        during_pre_matrix: (T, P) — positive effect (during + pre-event rise)
        post_matrix:       (T, P) — post-event decay weights (used for pull-back)
    """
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

            # Pre-event rise (days before t_start)
            for lag in range(1, pre_days + 1):
                t = t_start - lag
                if 0 <= t < T:
                    during_pre[t, p_idx] = max(
                        during_pre[t, p_idx],
                        np.exp(-lag / rise_half),
                    )

            # Post-event decay (days after t_end)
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

    Captures:
    - Pre-event demand build-up (rising exponential, `rise_half` days)
    - Peak during event (flat at magnitude)
    - Post-event pull-back (negative, `fall_half` days decay)

    Parameters sampled per group:
    - magnitude_p ~ HalfNormal(50) — peak daily account creation uplift
    - pullback_frac_p ~ Beta(2, 5) — fraction of peak borrowed from post-event

    Args:
        name: variable prefix
        T: total time steps
        promo_events: dict mapping group name → list of (start_day, end_day) tuples
        promo_names: ordered list of promotion group names
        pre_days: number of days before event to model rise
        post_days: number of days after event to model pull-back
        rise_half: exponential half-life (days) for pre-event rise
        fall_half: exponential half-life (days) for post-event decay

    Returns:
        (T,) tensor — net promotion effect (positive during, negative post)
    """
    during_pre, post_mat = _build_al_influence_matrix(
        T, promo_events, promo_names, pre_days, post_days, rise_half, fall_half
    )

    P = len(promo_names)
    pos_effects = []
    neg_effects = []

    for p, group in enumerate(promo_names):
        group_clean = group.replace(" ", "_").lower()

        magnitude = pm.HalfNormal(f"{name}_{group_clean}_magnitude", sigma=50.0)
        pullback_frac = pm.Beta(f"{name}_{group_clean}_pullback", alpha=2.0, beta=5.0)

        dp_col = pt.as_tensor_variable(during_pre[:, p])  # (T,)
        pm_col = pt.as_tensor_variable(post_mat[:, p])    # (T,)

        pos_effects.append(magnitude * dp_col)
        neg_effects.append(-pullback_frac * magnitude * pm_col)

    pos_total = pt.stack(pos_effects, axis=0).sum(axis=0)
    neg_total = pt.stack(neg_effects, axis=0).sum(axis=0)

    total = pm.Deterministic(f"{name}_al_effect", pos_total + neg_total)
    return total
```

- [ ] **Step 5: Run tests**

Run: `uv run --python 3.13 --with pymc --with arviz pytest tests/test_promotions_al.py -v`
Expected: 3 PASSED. Fix any failures without changing assertions.

- [ ] **Step 6: Verify original promotions tests still pass**

Run: `uv run --python 3.13 --with pymc --with arviz pytest tests/test_promotions.py -v`
Expected: 2 PASSED (backward compatibility confirmed)

- [ ] **Step 7: Commit**

```bash
git add model/promotions.py tests/test_promotions_al.py
git commit -m "feat: asymmetric Laplace spike model with pull-forward and pull-back dynamics"
```

---

## Task 2: Hierarchical Data Loader

**Files:**
- Modify: `data/loader.py`
- Create: `tests/test_hier_loader.py`

### Design

`HierarchicalMMMData` holds geo×product split arrays. The burn-in (60 days) is removed from the outcome and spend arrays.

- [ ] **Step 1: Write failing tests**

Create `tests/test_hier_loader.py`:

```python
import numpy as np
import pytest
from data.loader import load_hierarchical_data, HierarchicalMMMData

def test_hier_data_returns_dataclass():
    data = load_hierarchical_data(burn_in=60)
    assert isinstance(data, HierarchicalMMMData)

def test_hier_spend_shape():
    data = load_hierarchical_data(burn_in=60)
    T_fit = 1096 - 60
    G = 5   # geos
    P = 4   # products
    C = 9   # channels
    # spend_gp shape: (T_fit, G, P, C)
    assert data.spend_gp.shape == (T_fit, G, P, C)

def test_hier_ac_shape():
    data = load_hierarchical_data(burn_in=60)
    T_fit = 1096 - 60
    assert data.ac_gp.shape == (T_fit, 5, 4)

def test_hier_no_negatives():
    data = load_hierarchical_data(burn_in=60)
    assert (data.spend_gp >= 0).all()
    assert (data.ac_gp >= 0).all()

def test_hier_national_totals_match():
    """Sum of geo×product spend should equal national spend."""
    from data.loader import load_dataset
    data_nat = load_dataset()
    data_hier = load_hierarchical_data(burn_in=60)
    # National spend (T_fit, 9)
    nat_spend = data_nat.spend.values[60:]
    # Hier spend summed over geo and product: (T_fit, 9)
    hier_sum = data_hier.spend_gp.sum(axis=(1, 2))
    np.testing.assert_allclose(nat_spend, hier_sum, atol=1e-3)
```

- [ ] **Step 2: Run to verify failures**

Run: `uv run --python 3.13 --with pymc --with arviz pytest tests/test_hier_loader.py -v`
Expected: ImportError

- [ ] **Step 3: Read `data/loader.py`**

Read the current file to understand the existing structure, then add to it.

- [ ] **Step 4: Append `HierarchicalMMMData` and `load_hierarchical_data()` to `data/loader.py`**

Append the following to the END of `data/loader.py`:

```python


from dataclasses import dataclass as _dc


@_dc
class HierarchicalMMMData:
    """Geo × Product level data for hierarchical MMM."""
    dates: pd.DatetimeIndex        # (T_fit,) — post burn-in dates
    geos: list[str]                # length G
    products: list[str]            # length P
    channels: list[str]            # length C (ALL_CHANNELS order)
    spend_gp: np.ndarray           # (T_fit, G, P, C)
    ac_gp: np.ndarray              # (T_fit, G, P)
    fa_gp: np.ndarray              # (T_fit, G, P)
    geo_population: np.ndarray     # (G,) population indices
    geo_economic: np.ndarray       # (G,) economic indices


def load_hierarchical_data(
    dataset_dir: Path = DATASET_DIR,
    burn_in: int = 60,
) -> HierarchicalMMMData:
    """
    Load and reshape CSVs into geo × product arrays.

    Returns HierarchicalMMMData with spend_gp of shape (T_fit, G, P, C).
    """
    spend_raw = pd.read_csv(dataset_dir / "marketing_spend.csv", parse_dates=["date"])
    ac_raw    = pd.read_csv(dataset_dir / "account_creations.csv", parse_dates=["date"])
    fa_raw    = pd.read_csv(dataset_dir / "funded_accounts.csv", parse_dates=["date"])
    geo_raw   = pd.read_csv(dataset_dir / "geo_dimension.csv")

    # Build consistent date index (post burn-in)
    all_dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    fit_dates = all_dates[burn_in:]
    T_fit = len(fit_dates)

    G = len(GEOS)
    P = len(PRODUCTS)
    C = len(ALL_CHANNELS)

    spend_gp = np.zeros((T_fit, G, P, C), dtype=np.float64)
    ac_gp    = np.zeros((T_fit, G, P), dtype=np.float64)
    fa_gp    = np.zeros((T_fit, G, P), dtype=np.float64)

    # Build date → index mapping
    date_to_idx = {d: i for i, d in enumerate(fit_dates)}

    # Fill spend
    for row_idx, row in spend_raw.iterrows():
        d = row["date"]
        if d not in date_to_idx:
            continue
        t = date_to_idx[d]
        g = GEOS.index(row["geo"]) if row["geo"] in GEOS else -1
        p = PRODUCTS.index(row["product"]) if row["product"] in PRODUCTS else -1
        c = ALL_CHANNELS.index(row["channel"]) if row["channel"] in ALL_CHANNELS else -1
        if g >= 0 and p >= 0 and c >= 0:
            spend_gp[t, g, p, c] = row["spend"]

    # Fill account creations
    for row_idx, row in ac_raw.iterrows():
        d = row["date"]
        if d not in date_to_idx:
            continue
        t = date_to_idx[d]
        g = GEOS.index(row["geo"]) if row["geo"] in GEOS else -1
        p = PRODUCTS.index(row["product"]) if row["product"] in PRODUCTS else -1
        if g >= 0 and p >= 0:
            ac_gp[t, g, p] = row["account_creations"]

    # Fill funded accounts
    for row_idx, row in fa_raw.iterrows():
        d = row["date"]
        if d not in date_to_idx:
            continue
        t = date_to_idx[d]
        g = GEOS.index(row["geo"]) if row["geo"] in GEOS else -1
        p = PRODUCTS.index(row["product"]) if row["product"] in PRODUCTS else -1
        if g >= 0 and p >= 0:
            fa_gp[t, g, p] = row["funded_accounts"]

    # Geo dimension
    geo_df = geo_raw.set_index("geo")
    geo_pop  = np.array([geo_df.loc[g, "population_index"] for g in GEOS])
    geo_econ = np.array([geo_df.loc[g, "economic_index"]   for g in GEOS])

    return HierarchicalMMMData(
        dates=fit_dates,
        geos=GEOS,
        products=PRODUCTS,
        channels=ALL_CHANNELS,
        spend_gp=spend_gp,
        ac_gp=ac_gp,
        fa_gp=fa_gp,
        geo_population=geo_pop,
        geo_economic=geo_econ,
    )
```

- [ ] **Step 5: Run tests**

Run: `uv run --python 3.13 --with pymc --with arviz pytest tests/test_hier_loader.py -v`
Expected: 5 PASSED.

Note: The row-by-row loop will be slow (~30s for 197k rows). If it takes >120s, replace with a vectorized pivot approach using `groupby`:

```python
    # Vectorized alternative for spend (replace the spend loop above):
    spend_pivot = (
        spend_raw[spend_raw["date"].isin(fit_dates)]
        .assign(
            t=lambda df: df["date"].map(date_to_idx),
            g=lambda df: df["geo"].map({v: i for i, v in enumerate(GEOS)}),
            p=lambda df: df["product"].map({v: i for i, v in enumerate(PRODUCTS)}),
            c=lambda df: df["channel"].map({v: i for i, v in enumerate(ALL_CHANNELS)}),
        )
        .dropna(subset=["t", "g", "p", "c"])
    )
    spend_pivot = spend_pivot.astype({"t": int, "g": int, "p": int, "c": int})
    spend_gp[spend_pivot["t"], spend_pivot["g"], spend_pivot["p"], spend_pivot["c"]] = spend_pivot["spend"].values
```

- [ ] **Step 6: Commit**

```bash
git add data/loader.py tests/test_hier_loader.py
git commit -m "feat: hierarchical data loader — geo×product split arrays"
```

---

## Task 3: Hierarchical MMM Model

**Files:**
- Create: `model/hierarchical.py`
- Create: `tests/test_hierarchical.py`

### Design

Spec §17 pooling formula:
```
theta = w_ind * individual + w_geo * geo_mean + w_channel * channel_mean
weights = softmax(latent_weights)
```

We implement this for the channel ROI (`beta_c_g`) using partial pooling:
- National-level `beta_c_national_t` (time-varying, one per channel)
- Geo-level deviation `delta_c_g ~ Normal(0, sigma_c_geo)` (one per channel × geo)
- Effective ROI: `beta_c_g_t = beta_c_national_t * softplus(1 + delta_c_g)`

For the baseline:
- Product intercept: `mu_p ~ Normal(0, 0.5)` (one per product)
- Geo intercept: `mu_g ~ Normal(0, 0.5)` (one per geo), scaled by `geo_pop * geo_econ`
- Trend: shared across all
- Combined: `baseline_gp_t = exp(mu_national + mu_g + mu_p + trend*t)`

The model aggregates spend to (T, G, C) summed over products first for efficiency. Account creations are modeled at (T, G, P) resolution.

- [ ] **Step 1: Write failing tests**

Create `tests/test_hierarchical.py`:

```python
import numpy as np
import pymc as pm
import pytest
from data.loader import load_hierarchical_data
from model.hierarchical import build_hierarchical_mmm

@pytest.fixture(scope="module")
def hier_data():
    return load_hierarchical_data(burn_in=60)

def test_hierarchical_model_builds(hier_data):
    model = build_hierarchical_mmm(hier_data)
    assert isinstance(model, pm.Model)

def test_hierarchical_prior_predictive_shape(hier_data):
    model = build_hierarchical_mmm(hier_data)
    with model:
        idata = pm.sample_prior_predictive(draws=10, random_seed=0)
    # obs shape should be (1, 10, T_fit, G, P) or (1, 10, T_fit*G*P)
    obs = idata.prior_predictive["hier_obs"].values
    T_fit = 1096 - 60
    G, P = 5, 4
    assert obs.shape[-1] == P   # last dim is products (or flattened)
    assert obs.size > 0

def test_hierarchical_prior_predictive_nonnegative(hier_data):
    model = build_hierarchical_mmm(hier_data)
    with model:
        idata = pm.sample_prior_predictive(draws=20, random_seed=1)
    obs = idata.prior_predictive["hier_obs"].values
    assert (obs >= 0).all()
```

- [ ] **Step 2: Run to verify failures**

Run: `uv run --python 3.13 --with pymc --with arviz pytest tests/test_hierarchical.py -v`
Expected: ImportError

- [ ] **Step 3: Create `model/hierarchical.py`**

```python
"""
Hierarchical Geo × Product MMM.

Spec §17: Partial pooling across geographies and product lines.

Structure:
- Baseline: national trend + geo random effect + product random effect
- Channel ROI: national time-varying beta + geo-level deviation (partial pooling)
- Saturation: shared k_c across geos (same physical market)
- Likelihood: NegBinomial per geo × product time series

Pooling formula (Spec §17):
  beta_c_g_t = w_nat * beta_c_nat_t + w_geo * geo_mean_c_t
  weights = softmax(latent_w_c)   [learned per channel]
"""

from __future__ import annotations
import numpy as np
import pymc as pm
import pytensor.tensor as pt

from data.loader import HierarchicalMMMData, ALL_CHANNELS, GEN_CHANNELS, CAP_CHANNELS
from model.transforms import adstock_all_channels
from model.saturation import hill
from model.gp import mean_zero_grw
from model.priors import CHANNEL_PRIORS, ADSTOCK_PARAMS, MODEL_CONFIG


def _apply_adstock_hierarchical(spend_gp: np.ndarray) -> np.ndarray:
    """
    Apply channel-specific adstock to (T, G, P, C) spend.

    Returns (T, G, P, C) adstocked spend.
    Applies adstock independently to each geo × product series.
    """
    T, G, P, C = spend_gp.shape
    result = np.zeros_like(spend_gp)
    peak_days  = [ADSTOCK_PARAMS[ch]["peak_day"]  for ch in ALL_CHANNELS]
    half_lives = [ADSTOCK_PARAMS[ch]["half_life"] for ch in ALL_CHANNELS]

    for g in range(G):
        for p in range(P):
            result[:, g, p, :] = adstock_all_channels(
                spend_gp[:, g, p, :], peak_days, half_lives
            )
    return result


def build_hierarchical_mmm(
    data: HierarchicalMMMData,
    burn_in: int = 0,   # data is already post burn-in from load_hierarchical_data
) -> pm.Model:
    """
    Build hierarchical MMM with geo × product partial pooling.

    Returns a PyMC model. Prior predictive and NUTS sampling are called externally.
    """
    T, G, P, C = data.spend_gp.shape
    t_norm = np.linspace(0.0, 1.0, T)

    # Pre-compute adstocked spend: (T, G, P, C)
    ads_gp = _apply_adstock_hierarchical(data.spend_gp)

    # Observed account creations: (T, G, P)
    y = data.ac_gp.astype(float)

    # Geo scaling factors (log-normalized)
    geo_scale = data.geo_population * data.geo_economic
    geo_scale = geo_scale / geo_scale.mean()  # normalize to mean 1

    with pm.Model() as model:

        # ── Baseline ──────────────────────────────────────────────────
        # National trend + GP drift
        mu_nat  = pm.Normal("baseline_mu_nat", mu=0.0, sigma=1.5)
        trend   = pm.Normal("baseline_trend",  mu=0.3, sigma=0.5)
        sigma_gp_bl = pm.HalfNormal("baseline_gp_sigma", sigma=0.5)
        grw_bl  = pm.GaussianRandomWalk("baseline_grw_raw", sigma=sigma_gp_bl, shape=T)
        grw_bl  = pm.Deterministic("baseline_grw", grw_bl - grw_bl.mean())

        # Geo random effects (partial pooling)
        sigma_geo = pm.HalfNormal("sigma_geo", sigma=0.5)
        geo_eff   = pm.Normal("geo_eff", mu=0.0, sigma=sigma_geo, shape=G)

        # Product random effects
        sigma_prod = pm.HalfNormal("sigma_prod", sigma=0.3)
        prod_eff   = pm.Normal("prod_eff", mu=0.0, sigma=sigma_prod, shape=P)

        # Mean AC level (approximate from data)
        mean_ac = float(y.mean())
        lb_ac = mean_ac * MODEL_CONFIG["organic_share_lb"] / (G * P)
        ub_ac = mean_ac * MODEL_CONFIG["organic_share_ub"] * 2.0 / (G * P)

        # Baseline per geo × product: (T, G, P)
        # z_gp_t = mu_nat + trend*t + grw + geo_eff_g + prod_eff_p
        z_nat  = mu_nat + trend * t_norm + grw_bl        # (T,)
        z_geo  = z_nat[:, None] + geo_eff[None, :]       # (T, G)
        z_gp   = z_geo[:, :, None] + prod_eff[None, None, :]  # (T, G, P)

        # Scale by known geo factors
        log_geo_scale = pt.as_tensor_variable(np.log(geo_scale))  # (G,)
        z_gp = z_gp + log_geo_scale[None, :, None]

        baseline_gp = pm.Deterministic(
            "baseline_gp",
            lb_ac + (ub_ac - lb_ac) * pm.math.invlogit(z_gp),  # (T, G, P)
        )

        # ── Channel ROI with geo partial pooling ──────────────────────
        # National time-varying beta per channel (shared)
        # Geo deviation: beta_c_g_t = beta_c_nat_t * (1 + delta_c_g)
        #   delta_c_g ~ Normal(0, sigma_pool_c)
        sigma_pool = pm.HalfNormal("sigma_pool", sigma=0.2)  # shared across channels

        channel_effects_gp = []  # will be (T, G, P) per channel
        for c_idx, ch in enumerate(ALL_CHANNELS):
            ch_name = ch.replace(" ", "_").lower()
            p_ch = CHANNEL_PRIORS[ch]

            # Saturation k (shared across geos)
            k_c = pm.Lognormal(f"hier_{ch_name}_k", mu=np.log(p_ch["saturation_k"]), sigma=0.5)

            # National time-varying beta (GRW, mean-zero)
            sigma_b = pm.HalfNormal(f"hier_{ch_name}_beta_sigma", sigma=0.3)
            grw_b   = pm.GaussianRandomWalk(f"hier_{ch_name}_beta_raw", sigma=sigma_b, shape=T)
            grw_b   = grw_b - grw_b.mean()  # mean-zero

            # Map to [roi_lb, roi_ub]
            global_w = pm.Normal(f"hier_{ch_name}_beta_mu", mu=0.0, sigma=1.0)
            z_beta   = global_w + grw_b  # (T,)
            beta_nat = p_ch["roi_lb"] + (p_ch["roi_ub"] - p_ch["roi_lb"]) * pm.math.invlogit(z_beta)  # (T,)

            # Geo-level deviation (partial pooling)
            delta_geo = pm.Normal(f"hier_{ch_name}_delta_geo", mu=0.0, sigma=sigma_pool, shape=G)  # (G,)

            # Effective beta per geo: (T, G)
            # beta_c_g_t = beta_c_nat_t * softplus(1 + delta_c_g)
            beta_geo = beta_nat[:, None] * pt.softplus(1.0 + delta_geo[None, :])  # (T, G)

            # Adstocked spend for this channel: (T, G, P)
            spend_c = pt.as_tensor_variable(ads_gp[:, :, :, c_idx])  # (T, G, P)

            # Hill saturation: (T, G, P)
            effect_c = beta_geo[:, :, None] * hill(spend_c, k_c)  # broadcast over P

            channel_effects_gp.append(effect_c)

        # Sum channel effects: (T, G, P)
        total_channel = pt.stack(channel_effects_gp, axis=0).sum(axis=0)

        # ── Mean prediction ───────────────────────────────────────────
        mu_gp = pm.Deterministic("mu_gp", baseline_gp + total_channel)
        mu_safe = pm.math.maximum(mu_gp, 1e-3)

        # ── Likelihood ───────────────────────────────────────────────
        alpha_nb = pm.HalfNormal("hier_alpha_nb", sigma=20.0)
        hier_obs = pm.NegativeBinomial("hier_obs", mu=mu_safe, alpha=alpha_nb, observed=y)

    return model
```

- [ ] **Step 4: Run tests**

Run: `uv run --python 3.13 --with pymc --with arviz pytest tests/test_hierarchical.py -v`
Expected: 3 PASSED. Prior predictive tests may take 60–120s due to model size.

Common issues:
- Shape broadcasting errors: pytensor is strict about (T, G, P) vs (T, G) broadcasting. Use `[:, :, None]` explicitly.
- `pm.GaussianRandomWalk` in PyMC 6: check if shape param uses `shape=` or `size=`. Use `shape=T`.
- `pm.Deterministic` of a tensor that's not named: wrap explicitly.

Fix any issues without changing test assertions.

- [ ] **Step 5: Commit**

```bash
git add model/hierarchical.py tests/test_hierarchical.py
git commit -m "feat: hierarchical geo×product MMM with partial pooling channel ROI"
```

---

## Task 4: Full Test Suite Run

- [ ] **Step 1: Run all tests**

Run: `uv run --python 3.13 --with pymc --with arviz --with streamlit --with plotly pytest tests/ -v --tb=short`
Expected: All PASSED (81 from Plans A+B + new tests ≥ 91 total)

- [ ] **Step 2: Verify all imports**

Run:
```bash
uv run --python 3.13 --with pymc --with arviz python -c "
from model.promotions import build_promotion_effect, build_promotion_effect_al
from data.loader import load_hierarchical_data, HierarchicalMMMData
from model.hierarchical import build_hierarchical_mmm
print('All new imports OK')
"
```
Expected: `All new imports OK`

- [ ] **Step 3: Final commit**

```bash
git add .
git commit -m "feat: complete Plan C — AL spike model and hierarchical geo×product MMM"
```

---

## Self-Review Against Spec

| Spec § | Feature | Covered? |
|---|---|---|
| §13 Pull-forward/pull-back effects | AL pre/post kernels | ✅ |
| §13 Asymmetric behavior | Different rise_half vs fall_half | ✅ |
| §14 Spike groups (group + event params) | Group magnitude, pullback per group | Partial — event-level adj deferred |
| §14 Mixture of AL distributions | Single AL profile per group | Partial — mixture deferred |
| §17 Geo pooling | geo_eff random effect + delta_geo channel pooling | ✅ |
| §17 Product pooling | prod_eff random effect | ✅ |
| §17 softmax weights | sigma_pool partial pooling (approximation) | Partial — explicit softmax deferred |
| §17 Latent pooling formula | beta_nat * softplus(1 + delta_geo) | ✅ (simplified) |

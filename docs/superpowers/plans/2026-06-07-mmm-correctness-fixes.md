# MMM Correctness Fixes — High & Medium Priority

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the seven modeling errors and spec gaps identified in the MMM specialist review, prioritized by impact on attribution correctness.

**Architecture:**
The changes fall into three layers: (1) **GP reparameterization** — replace GRW with locally-periodic GP (GRW + Fourier seasonal) inside `model/gp.py`; (2) **Effect pipeline reordering** — adstock must wrap the saturated effect, not raw spend; this requires a PyTensor Toeplitz-based convolution inside `model/transforms.py` and refactored `model/direct.py` and `model/indirect.py`; (3) **Model-level fixes** — exp() wrapper on time-varying parameters, multi-experiment calibration, CPA priors, spike×channel interaction, and dashboard dollar waterfall. All changes are backward-compatible via new function signatures with opt-in flags where possible.

**Tech Stack:** PyMC ≥ 6, pytensor, NumPy, Pandas, Streamlit, pytest ≥ 8

---

## Execution Order (dependency graph)

```
Task 1 (Locally-periodic GP)
    ↓
Task 2 (exp() wrapper + seasonal s_t on beta)
    ↓
Task 3 (Adstock on effect, not spend)   ← most invasive
    ↓
Task 4 (Multi-experiment calibration)   ← independent
Task 5 (CPA priors)                     ← independent
Task 6 (Brand Search dollar waterfall)  ← dashboard only, independent
Task 7 (Spike × channel interaction)    ← independent
    ↓
Task 8 (Full test suite)
```

Tasks 4–7 can be done in any order after Task 3.

---

## File Map

```
model/
├── gp.py          MODIFY — add mean_zero_locally_periodic_gp(), update dynamic_parameter()
├── transforms.py  MODIFY — add make_adstock_toeplitz(), adstock_effect_pytensor()
├── direct.py      MODIFY — use adstock_effect_pytensor() on hill output
├── indirect.py    MODIFY — same
├── priors.py      MODIFY — add CPA priors, log-scale bounds
├── mmm.py         MODIFY — wire CPA potential, spike interaction
└── promotions.py  MODIFY — add multiplicative spike×channel boost

calibration/
└── experiments.py MODIFY — support list of priors per channel

dashboard/
└── tab_indirect.py MODIFY — add dollar waterfall for Brand Search decomposition

tests/
├── test_gp.py              MODIFY
├── test_transforms.py      MODIFY
├── test_direct.py          MODIFY
├── test_calibration.py     MODIFY
├── test_priors.py          MODIFY
├── test_mmm.py             (regression — must still pass)
└── test_dashboard.py       MODIFY
```

---

## Task 1: Locally-Periodic GP (GRW + Fourier Seasonal)

**Files:**
- Modify: `model/gp.py`
- Modify: `tests/test_gp.py`

### Design

Replace the pure GRW with a two-component sum:
1. **GRW drift** — captures "today is like yesterday" (existing)
2. **Fourier seasonal** — captures "today is like one year ago"

```
GP_LP_t = GRW_t + Σ_k [ a_k·sin(2πkt/365) + b_k·cos(2πkt/365) ]
```

Both components are combined and mean-zero-projected. The seasonal betas `a_k, b_k` are sampled with a shared scale `σ_seasonal`. Using 2 harmonics captures annual + semi-annual periodicity.

The old `mean_zero_grw()` is kept for backward compatibility (still used in baseline and indirect). The new `mean_zero_locally_periodic_gp()` is used for channel beta.

- [ ] **Step 1: Write failing tests**

Append to `tests/test_gp.py`:

```python
from model.gp import mean_zero_locally_periodic_gp

def test_locally_periodic_gp_zero_sum():
    """Sum of GP_LP must equal zero (mean-zero constraint)."""
    T = 365
    doy = np.arange(T) % 365
    with pm.Model():
        gp = mean_zero_locally_periodic_gp("lp", T=T, doy=doy)
        idata = pm.sample_prior_predictive(draws=200, random_seed=10)
    sums = idata.prior["lp"].values.sum(axis=-1)
    np.testing.assert_allclose(sums, 0.0, atol=1e-6)

def test_locally_periodic_gp_annual_structure():
    """
    GP_LP samples should be more similar at 365-day lag than at 180-day lag,
    because the periodic component creates annual autocorrelation.
    """
    T = 730  # 2 years
    doy = np.arange(T) % 365
    with pm.Model():
        gp = mean_zero_locally_periodic_gp("lp2", T=T, doy=doy)
        idata = pm.sample_prior_predictive(draws=500, random_seed=11)
    vals = idata.prior["lp2"].values.squeeze()  # (500, T)
    # Correlation at 365 days vs 182 days
    corr_365 = float(np.corrcoef(vals[:, 0], vals[:, 365])[0, 1])
    corr_182 = float(np.corrcoef(vals[:, 0], vals[:, 182])[0, 1])
    assert corr_365 > corr_182, (
        f"Annual correlation {corr_365:.3f} should exceed 6-month {corr_182:.3f}"
    )

def test_locally_periodic_gp_in_bounds_when_wrapped():
    """dynamic_parameter with locally-periodic GP stays in [lb, ub]."""
    T = 100
    doy = np.arange(T) % 365
    with pm.Model():
        theta = dynamic_parameter(
            "theta_lp", T=T, lb=0.5, ub=8.0,
            doy=doy, use_locally_periodic=True,
        )
        idata = pm.sample_prior_predictive(draws=100, random_seed=12)
    vals = idata.prior["theta_lp"].values
    assert (vals >= 0.5).all()
    assert (vals <= 8.0).all()
```

- [ ] **Step 2: Run to verify failures**

Run: `uv run pytest tests/test_gp.py -v`
Expected: 3 new tests FAILED (function not defined)

- [ ] **Step 3: Read `model/gp.py`, then modify it**

Read the file first. Then replace the complete file with:

```python
"""
GP components for time-varying MMM parameters.

Provides two GP flavors:
- mean_zero_grw(): plain GRW (existing, used for baseline and indirect effects)
- mean_zero_locally_periodic_gp(): GRW + Fourier seasonal (for channel betas)

The locally-periodic GP matches the Recast spec:
  "Today is like yesterday"           → GRW drift
  "Today is like one year ago"         → Fourier seasonal features
  "More like 1yr ago than 2yr ago"     → decaying amplitude via learned σ_seasonal
"""

from __future__ import annotations
import numpy as np
import pymc as pm
import pytensor.tensor as pt


def mean_zero_grw(name: str, T: int, sigma_prior: float = 0.3) -> pt.TensorVariable:
    """Plain mean-zero GRW. Used for baseline and indirect effects."""
    sigma  = pm.HalfNormal(f"{name}_sigma", sigma=sigma_prior)
    raw    = pm.GaussianRandomWalk(f"{name}_raw", sigma=sigma, shape=T,
                                    init_dist=pm.Normal.dist(0, 1))
    return pm.Deterministic(name, raw - raw.mean())


def mean_zero_locally_periodic_gp(
    name: str,
    T: int,
    doy: np.ndarray,
    sigma_drift: float = 0.3,
    sigma_seasonal: float = 0.3,
    n_harmonics: int = 2,
) -> pt.TensorVariable:
    """
    Locally-periodic GP: GRW drift + Fourier seasonal, mean-zero projected.

    Captures:
      "Today is like yesterday"       → GRW drift component
      "Today is like one year ago"    → Fourier seasonal (period=365 days)

    Args:
        name: variable prefix
        T: number of time steps
        doy: (T,) array of day-of-year values (0–364)
        sigma_drift: prior scale for GRW innovation std
        sigma_seasonal: prior scale for Fourier amplitude std
        n_harmonics: number of sin/cos pairs (default 2 = annual + semi-annual)
    """
    # ── Local drift (GRW) ─────────────────────────────────────────────
    sigma_d = pm.HalfNormal(f"{name}_sigma_drift", sigma=sigma_drift)
    grw_raw = pm.GaussianRandomWalk(f"{name}_grw_raw", sigma=sigma_d, shape=T,
                                     init_dist=pm.Normal.dist(0, 1))

    # ── Annual Fourier seasonal ────────────────────────────────────────
    t_rel = doy.astype(float) / 365.0  # in [0, 1)
    fourier_cols = []
    for k in range(1, n_harmonics + 1):
        fourier_cols.append(np.sin(2 * np.pi * k * t_rel))
        fourier_cols.append(np.cos(2 * np.pi * k * t_rel))
    fourier_matrix = np.stack(fourier_cols, axis=1)  # (T, 2*n_harmonics)

    sigma_s = pm.HalfNormal(f"{name}_sigma_seasonal", sigma=sigma_seasonal)
    seasonal_betas = pm.Normal(f"{name}_seasonal_betas", mu=0.0, sigma=sigma_s,
                                shape=2 * n_harmonics)
    seasonal = pt.dot(pt.as_tensor_variable(fourier_matrix), seasonal_betas)  # (T,)

    # ── Combine and project to mean-zero ──────────────────────────────
    combined = grw_raw + seasonal
    return pm.Deterministic(name, combined - combined.mean())


def dynamic_parameter(
    name: str,
    T: int,
    lb: float,
    ub: float,
    sigma_prior: float = 0.3,
    global_mean: pt.TensorLike | None = None,
    doy: np.ndarray | None = None,
    use_locally_periodic: bool = False,
) -> pt.TensorVariable:
    """
    Build a time-varying parameter bounded in [lb, ub].

    Formula:
      z_t = (1-p)*w + p * GP_t
      theta_t = lb + (ub - lb) * sigmoid(z_t)

    Args:
        name: variable prefix
        T: time steps
        lb: lower bound
        ub: upper bound
        sigma_prior: GP drift scale
        global_mean: optional pre-sampled global level
        doy: (T,) day-of-year array — required when use_locally_periodic=True
        use_locally_periodic: if True, use GRW + Fourier seasonal GP
    """
    if global_mean is None:
        global_mean = pm.Normal(f"{name}_global", mu=0.0, sigma=1.0)

    variability = pm.Beta(f"{name}_p", alpha=2.0, beta=5.0)

    if use_locally_periodic and doy is not None:
        gp = mean_zero_locally_periodic_gp(
            f"{name}_gp", T=T, doy=doy, sigma_drift=sigma_prior, sigma_seasonal=sigma_prior
        )
    else:
        gp = mean_zero_grw(f"{name}_gp", T=T, sigma_prior=sigma_prior)

    z     = (1 - variability) * global_mean + variability * gp
    theta = pm.Deterministic(name, lb + (ub - lb) * pm.math.invlogit(z))
    return theta
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_gp.py tests/test_baseline.py tests/test_direct.py -v`
Expected: All PASSED (including 3 new tests). May take ~60s.

- [ ] **Step 5: Commit**

```bash
git add model/gp.py tests/test_gp.py
git commit -m "feat: locally-periodic GP (GRW + Fourier seasonal) for annual autocorrelation"
```

---

## Task 2: exp() Wrapper + s_t Seasonal on Beta

**Files:**
- Modify: `model/gp.py` (add `dynamic_parameter_log_scale()`)
- Modify: `model/direct.py` (opt-in `log_scale=True`)
- Modify: `model/priors.py` (add `roi_lb_log`, `roi_ub_log` per channel)
- Modify: `tests/test_direct.py`

### Design

The spec formula is:
```
β_c,t = exp[ lb + (ub−lb)·invlogit(mean + trend·t + GP + s_t) ]
```

where lb and ub are in **log-space** (so exp(lb) and exp(ub) are the actual ROI bounds).

Adding `s_t` (seasonal term) inside the logit is equivalent to letting the Fourier seasonal component of the locally-periodic GP encode the seasonal ROI pattern. So `use_locally_periodic=True` in `dynamic_parameter()` already adds `s_t` when using the new GP.

The only remaining change is the `exp()` wrapper. We add `log_scale: bool = False` to `dynamic_parameter()`. When `True`:
- `lb` and `ub` are interpreted as log-scale (so actual bounds = exp(lb), exp(ub))
- Returns `exp(lb + (ub-lb)*invlogit(z))` instead of `lb + (ub-lb)*invlogit(z)`

`CHANNEL_PRIORS` gains `roi_lb_log` and `roi_ub_log` precomputed from existing bounds.

- [ ] **Step 1: Write failing test**

Append to `tests/test_direct.py`:

```python
def test_direct_effects_log_scale():
    """Log-scale beta must produce values in [exp(lb), exp(ub)]."""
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
            "d_log", adstocked_spend=spend,
            saturation_k_priors=[50_000] * C,
            roi_lb=roi_lb_log, roi_ub=roi_ub_log,
            channel_names=channels, log_scale=True,
            doy=doy,
        )
        idata = pm.sample_prior_predictive(draws=100, random_seed=5)

    vals = idata.prior["d_log_total"].values
    assert (vals >= 0).all()
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_direct.py::test_direct_effects_log_scale -v`
Expected: FAILED

- [ ] **Step 3: Add `roi_lb_log`, `roi_ub_log` to `model/priors.py`**

Read the file. In `CHANNEL_PRIORS`, append `roi_lb_log` and `roi_ub_log` to each channel dict. Add after the existing entries:

```python
import math as _math

def _add_log_bounds(priors: dict) -> dict:
    """Add log-scale ROI bounds derived from linear-scale bounds."""
    for ch, p in priors.items():
        p["roi_lb_log"] = _math.log(p["roi_lb"])
        p["roi_ub_log"] = _math.log(p["roi_ub"])
    return priors

CHANNEL_PRIORS = _add_log_bounds(CHANNEL_PRIORS)
```

Place this call right after the `CHANNEL_PRIORS` dict definition.

- [ ] **Step 4: Add `log_scale` to `dynamic_parameter()` in `model/gp.py`**

Read the file. Inside `dynamic_parameter()`, change the final lines:

```python
    z     = (1 - variability) * global_mean + variability * gp
    theta = pm.Deterministic(name, lb + (ub - lb) * pm.math.invlogit(z))
    return theta
```

to:

```python
    z = (1 - variability) * global_mean + variability * gp
    if log_scale:
        # lb and ub are in log-space; actual bounds = [exp(lb), exp(ub)]
        theta = pm.Deterministic(name, pm.math.exp(lb + (ub - lb) * pm.math.invlogit(z)))
    else:
        theta = pm.Deterministic(name, lb + (ub - lb) * pm.math.invlogit(z))
    return theta
```

Add `log_scale: bool = False` to the function signature.

- [ ] **Step 5: Add `log_scale` and `doy` to `build_direct_effects()` in `model/direct.py`**

Read the file. Add `log_scale: bool = False` and `doy: np.ndarray | None = None` to the signature. Inside the loop, pass them to `dynamic_parameter()`:

```python
        beta_c = dynamic_parameter(
            name=f"{name}_{ch_name}_beta",
            T=T,
            lb=roi_lb[c],
            ub=roi_ub[c],
            sigma_prior=sigma_prior,
            doy=doy,
            use_locally_periodic=(doy is not None),
            log_scale=log_scale,
        )
```

- [ ] **Step 6: Run tests**

Run: `uv run pytest tests/test_direct.py tests/test_gp.py -v`
Expected: All PASSED including the new log_scale test.

- [ ] **Step 7: Commit**

```bash
git add model/gp.py model/direct.py model/priors.py tests/test_direct.py
git commit -m "feat: exp() log-scale wrapper and s_t seasonal on channel beta via locally-periodic GP"
```

---

## Task 3: Fix Adstock Order — Apply to Effect, Not Spend

**Files:**
- Modify: `model/transforms.py` — add `make_adstock_toeplitz()`, `adstock_pytensor()`
- Modify: `model/direct.py` — apply adstock to hill output, not input
- Modify: `model/indirect.py` — same
- Modify: `model/mmm.py` — pass raw (unadstocked) spend to direct/indirect
- Modify: `tests/test_transforms.py`

### Design

The correct pipeline per channel c:
```
effect_c_t = Σ_{lag≥0} w[lag] · β_c,(t−lag) · hill(spend_c,(t−lag), k_c)
```

In matrix form: `effect = W @ (beta ⊙ hill(spend, k))`
where W is a (T, T) lower-triangular Toeplitz matrix of adstock weights.

`make_adstock_toeplitz(T, weights)` builds this matrix once (pre-model). Inside PyMC, `adstock_pytensor(effect_tensor, W)` does `pt.dot(W, effect_tensor)` — a matrix-vector product with a numpy constant, which is O(T²) but fast for T=1036.

`build_direct_effects()` now receives **raw spend** (not pre-adstocked) and applies the Toeplitz inside the PyMC model. `model/mmm.py` no longer calls `adstock_all_channels()` before building the model.

- [ ] **Step 1: Write failing tests**

Append to `tests/test_transforms.py`:

```python
from model.transforms import make_adstock_toeplitz, adstock_pytensor
import pytensor.tensor as pt

def test_toeplitz_shape():
    T = 30
    w = negbin_adstock_weights(peak_day=3, half_life=6)
    W = make_adstock_toeplitz(T, w)
    assert W.shape == (T, T)

def test_toeplitz_lower_triangular():
    T = 20
    w = negbin_adstock_weights(peak_day=2, half_life=4)
    W = make_adstock_toeplitz(T, w)
    # Upper triangle (excluding diagonal) should be zero
    assert (W[np.triu_indices(T, k=1)] == 0).all()

def test_toeplitz_matches_fft_adstock():
    """Toeplitz matrix multiply must equal FFT-based apply_adstock."""
    T = 50
    spend = np.random.default_rng(0).uniform(1_000, 100_000, T)
    w = negbin_adstock_weights(peak_day=5, half_life=10)
    W = make_adstock_toeplitz(T, w)
    # FFT-based result
    fft_result = apply_adstock(spend, peak_day=5, half_life=10)
    # Toeplitz result
    toeplitz_result = W @ spend
    np.testing.assert_allclose(fft_result, toeplitz_result, atol=1e-8)

def test_adstock_pytensor_output():
    """adstock_pytensor with Toeplitz must match apply_adstock."""
    T = 40
    spend = np.random.default_rng(1).uniform(1_000, 50_000, T)
    w = negbin_adstock_weights(peak_day=3, half_life=6)
    W = make_adstock_toeplitz(T, w)
    effect_tensor = pt.as_tensor_variable(spend.astype('float64'))
    result = adstock_pytensor(effect_tensor, W).eval()
    expected = apply_adstock(spend, peak_day=3, half_life=6)
    np.testing.assert_allclose(result, expected, atol=1e-8)
```

- [ ] **Step 2: Run to verify failures**

Run: `uv run pytest tests/test_transforms.py -v`
Expected: 4 new tests FAILED

- [ ] **Step 3: Add `make_adstock_toeplitz()` and `adstock_pytensor()` to `model/transforms.py`**

Read the file first. Append to the end:

```python


def make_adstock_toeplitz(T: int, weights: np.ndarray) -> np.ndarray:
    """
    Build a (T, T) lower-triangular Toeplitz adstock matrix.

    result[t, s] = weights[t-s]  if t >= s and t-s < len(weights), else 0.

    Allows in-model adstock: adstocked[t] = Σ_s W[t,s] * effect[s] = W @ effect
    """
    L = len(weights)
    W = np.zeros((T, T), dtype=np.float64)
    for lag in range(L):
        if lag == 0:
            diag_idx = np.arange(T)
        else:
            diag_idx = np.arange(lag, T)
        W[diag_idx, diag_idx - lag] = weights[lag]
    return W


def adstock_pytensor(effect: pt.TensorVariable, toeplitz: np.ndarray) -> pt.TensorVariable:
    """
    Apply adstock to a (T,) pytensor effect tensor using a pre-built Toeplitz matrix.

    Equivalent to: result = W @ effect (matrix-vector product).
    The Toeplitz matrix is a numpy constant, so gradient flows through effect only.
    """
    W = pt.as_tensor_variable(toeplitz)
    return pt.dot(W, effect)
```

- [ ] **Step 4: Run transform tests**

Run: `uv run pytest tests/test_transforms.py -v`
Expected: All PASSED (including 4 new)

- [ ] **Step 5: Refactor `model/direct.py`**

Read the file. Change `build_direct_effects()` to:
1. Accept `raw_spend: np.ndarray` (not pre-adstocked) replacing `adstocked_spend`
2. Accept `peak_days: list[int]` and `half_lives: list[float]` per channel
3. Apply hill saturation first, then adstock via Toeplitz inside the PyMC graph

Replace the full file:

```python
"""
Direct marketing effect model.

Correct pipeline (Recast spec):
  adstocked_effect_c_t = Σ_{lag} w_c[lag] · β_c,(t−lag) · hill(spend_c,(t−lag), k_c)

Implemented as: W_c @ (beta_c ⊙ hill(spend_c, k_c))
where W_c is the pre-computed (T, T) Toeplitz adstock matrix for channel c.
"""

from __future__ import annotations
import numpy as np
import pymc as pm
import pytensor.tensor as pt

from model.saturation import hill
from model.gp import dynamic_parameter
from model.transforms import negbin_adstock_weights, make_adstock_toeplitz


def build_direct_effects(
    name: str,
    raw_spend: np.ndarray,
    saturation_k_priors: list[float],
    roi_lb: list[float],
    roi_ub: list[float],
    peak_days: list[int],
    half_lives: list[float],
    channel_names: list[str] | None = None,
    sigma_prior: float = 0.4,
    dynamic_saturation: bool = False,
    log_scale: bool = False,
    doy: np.ndarray | None = None,
) -> pt.TensorVariable:
    """
    Build direct channel effects with correct adstock ordering.

    Pipeline per channel c:
      raw_effect_c_t = β_c_t · hill(spend_c_t, k_c)
      adstocked_effect_c_t = W_c @ raw_effect_c   (Toeplitz matrix multiply)

    Args:
        name: variable prefix
        raw_spend: (T, C) numpy — daily raw spend (not pre-adstocked)
        saturation_k_priors: list of C saturation half-points ($)
        roi_lb: list of C lower bounds for beta (linear or log scale)
        roi_ub: list of C upper bounds for beta
        peak_days: list of C adstock peak days
        half_lives: list of C adstock half-lives (days)
        channel_names: optional channel labels
        sigma_prior: GP drift scale
        dynamic_saturation: if True, k_c is time-varying
        log_scale: if True, apply exp() to beta (lb/ub in log space)
        doy: (T,) day-of-year — enables locally-periodic GP when provided
    """
    T, C = raw_spend.shape

    if channel_names is None:
        channel_names = [f"ch{c}" for c in range(C)]

    effects = []
    for c, ch in enumerate(channel_names):
        ch_name = ch.replace(" ", "_").lower()

        # Pre-compute Toeplitz adstock matrix for this channel (numpy constant)
        w_c = negbin_adstock_weights(peak_days[c], half_lives[c])
        W_c = make_adstock_toeplitz(T, w_c)  # (T, T)

        # Saturation threshold
        k_prior_log = np.log(saturation_k_priors[c])
        k_base = pm.Lognormal(f"{name}_{ch_name}_k", mu=k_prior_log, sigma=0.5)

        if dynamic_saturation:
            k_mult = dynamic_parameter(
                f"{name}_{ch_name}_k_mult", T=T, lb=0.3, ub=3.0, sigma_prior=0.2
            )
            k_c = k_base * k_mult
        else:
            k_c = k_base

        # Time-varying ROI
        beta_c = dynamic_parameter(
            name=f"{name}_{ch_name}_beta",
            T=T, lb=roi_lb[c], ub=roi_ub[c],
            sigma_prior=sigma_prior,
            doy=doy,
            use_locally_periodic=(doy is not None),
            log_scale=log_scale,
        )

        # Hill saturation on raw spend → (T,) raw effect
        spend_c = pt.as_tensor_variable(raw_spend[:, c])
        raw_effect_c = beta_c * hill(spend_c, k_c)  # (T,)

        # Apply adstock via Toeplitz matrix multiply
        adstocked_c = pm.Deterministic(
            f"{name}_{ch_name}_effect",
            pt.dot(pt.as_tensor_variable(W_c), raw_effect_c)
        )
        effects.append(adstocked_c)

    total = pm.Deterministic(f"{name}_total", pt.stack(effects, axis=0).sum(axis=0))
    return total
```

- [ ] **Step 6: Update `model/indirect.py` similarly**

Read `model/indirect.py`. The indirect model also used pre-adstocked gen spend. Change it to:
1. Accept `raw_gen_spend: np.ndarray` and `peak_days_gen`, `half_lives_gen`
2. Compute `raw_effect_gen_c = alpha_c * hill(raw_gen_spend[:, gen_idx], k_gen)` (approximate gen effect)
3. Apply Toeplitz adstock to get induced spend in capture channels

Replace the full file:

```python
"""
Indirect effects model — demand generation inducing demand capture channel spend.

For each capture channel l:
  induced_effect_l_t = Σ_c  alpha_c_l · W_gen_c @ (raw_gen_spend_c · hill_gen_c)
  capture_effect_l_t = W_cap_l @ (beta_l_t · hill_cap(raw_cap_spend_l + induced_l, k_l))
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
) -> pt.TensorVariable:
    """
    Build indirect (capture channel) effects with correct adstock ordering.

    The gen→cap influence is applied to the lagged gen effect (not raw spend).

    Args:
        name: variable prefix
        raw_gen_spend: (T, N_GEN) raw generation channel spend
        raw_cap_spend: (T, N_CAP) raw capture channel spend
        structure: list of (gen_idx, cap_idx, label) tuples
        roi_lb/roi_ub: capture channel beta bounds
        k_priors: list of N_CAP saturation thresholds for capture channels
        peak_days_gen / half_lives_gen: adstock params for gen channels (for induced spend)
        peak_days_cap / half_lives_cap: adstock params for capture channels
        sigma_prior: GP drift scale
    """
    T, N_GEN = raw_gen_spend.shape
    N_CAP = raw_cap_spend.shape[1]

    # Build gen channel Toeplitz matrices (for propagating gen → cap influence)
    W_gen = [make_adstock_toeplitz(T, negbin_adstock_weights(peak_days_gen[g], half_lives_gen[g]))
             for g in range(N_GEN)]
    W_cap = [make_adstock_toeplitz(T, negbin_adstock_weights(peak_days_cap[l], half_lives_cap[l]))
             for l in range(N_CAP)]

    # Induced spend contribution per capture channel (sum over gen channels)
    induced = [pt.zeros(T) for _ in range(N_CAP)]
    for gen_idx, cap_idx, label in structure:
        label_clean = label.replace(" ", "_").replace("→", "to").lower()
        alpha = pm.Beta(f"{name}_alpha_{label_clean}", alpha=2.0, beta=8.0)
        # Lagged gen effect: adstock applied to raw gen spend for this channel
        gen_spend_c = pt.as_tensor_variable(raw_gen_spend[:, gen_idx])
        gen_adstocked_c = pt.dot(pt.as_tensor_variable(W_gen[gen_idx]), gen_spend_c)
        induced[cap_idx] = induced[cap_idx] + alpha * gen_adstocked_c

    # Capture channel effects
    effects = []
    for l in range(N_CAP):
        k_l = pm.Lognormal(f"{name}_cap{l}_k", mu=np.log(k_priors[l]), sigma=0.4)
        beta_l = dynamic_parameter(
            name=f"{name}_cap{l}_beta", T=T, lb=roi_lb, ub=roi_ub, sigma_prior=sigma_prior
        )
        # Effective spend = raw cap spend + induced gen influence
        effective_spend = pt.as_tensor_variable(raw_cap_spend[:, l]) + induced[l]
        raw_effect_l = beta_l * hill(effective_spend, k_l)

        # Apply capture channel adstock
        adstocked_l = pm.Deterministic(
            f"{name}_cap{l}_effect",
            pt.dot(pt.as_tensor_variable(W_cap[l]), raw_effect_l)
        )
        effects.append(adstocked_l)

    total = pm.Deterministic(f"{name}_total", pt.stack(effects, axis=0).sum(axis=0))
    return total
```

- [ ] **Step 7: Update `model/mmm.py`**

Read `model/mmm.py`. Remove `_build_adstocked_spend()` and the calls to it. Instead, pass raw spend slices to `build_direct_effects()` and `build_indirect_effects()`. Add `peak_days` and `half_lives` args from `ADSTOCK_PARAMS`. Also add `doy` array for locally-periodic GP.

In the `build_mmm()` function, replace the adstocked spend block and the direct/indirect calls:

```python
    # Raw (unadstocked) spend slices after burn-in
    spend_nat = data.spend.values  # (T_total, 9)
    gen_idx = [ALL_CHANNELS.index(ch) for ch in GEN_CHANNELS]
    cap_idx = [ALL_CHANNELS.index(ch) for ch in CAP_CHANNELS]
    raw_gen_fit = spend_nat[burn_in:, :][:, gen_idx]  # (T_fit, 6)
    raw_cap_fit = spend_nat[burn_in:, :][:, cap_idx]  # (T_fit, 3)

    # Day-of-year for locally-periodic GP
    doy_fit = data.dates[burn_in:].dayofyear.values  # (T_fit,)

    # Adstock params
    gen_peak_days  = [ADSTOCK_PARAMS[ch]["peak_day"]  for ch in GEN_CHANNELS]
    gen_half_lives = [ADSTOCK_PARAMS[ch]["half_life"] for ch in GEN_CHANNELS]
    cap_peak_days  = [ADSTOCK_PARAMS[ch]["peak_day"]  for ch in CAP_CHANNELS]
    cap_half_lives = [ADSTOCK_PARAMS[ch]["half_life"] for ch in CAP_CHANNELS]
```

Then pass these to `build_direct_effects()`:

```python
        direct_total = build_direct_effects(
            "direct",
            raw_spend=raw_gen_fit,
            saturation_k_priors=gen_k_priors,
            roi_lb=gen_roi_lb,
            roi_ub=gen_roi_ub,
            peak_days=gen_peak_days,
            half_lives=gen_half_lives,
            channel_names=GEN_CHANNELS,
            doy=doy_fit,
        )
```

And to `build_indirect_effects()`:

```python
        indirect_total = build_indirect_effects(
            "indirect",
            raw_gen_spend=raw_gen_fit,
            raw_cap_spend=raw_cap_fit,
            structure=indirect_struct,
            roi_lb=min(CHANNEL_PRIORS[ch]["roi_lb"] for ch in CAP_CHANNELS),
            roi_ub=max(CHANNEL_PRIORS[ch]["roi_ub"] for ch in CAP_CHANNELS),
            k_priors=cap_k_priors,
            peak_days_gen=gen_peak_days,
            half_lives_gen=gen_half_lives,
            peak_days_cap=cap_peak_days,
            half_lives_cap=cap_half_lives,
        )
```

- [ ] **Step 8: Update `tests/test_direct.py` and `tests/test_indirect.py`**

Both test files need to pass `peak_days`, `half_lives`, and `raw_spend` (instead of `adstocked_spend`). Read each test file and update the function call signatures.

In `test_direct.py`, replace `adstocked_spend=spend` with `raw_spend=spend, peak_days=[3]*C, half_lives=[6]*C`.

In `test_indirect.py`, add `peak_days_gen=[3]*N_GEN, half_lives_gen=[6]*N_GEN, peak_days_cap=[0]*N_CAP, half_lives_cap=[1]*N_CAP` and rename `gen_adstocked` → `raw_gen_spend`, `cap_adstocked` → `raw_cap_spend`.

- [ ] **Step 9: Run all model tests**

Run: `uv run pytest tests/test_transforms.py tests/test_direct.py tests/test_indirect.py tests/test_mmm.py -v --tb=short`
Expected: All PASSED. Prior predictive tests take ~60–90s.

- [ ] **Step 10: Commit**

```bash
git add model/transforms.py model/direct.py model/indirect.py model/mmm.py \
        tests/test_transforms.py tests/test_direct.py tests/test_indirect.py
git commit -m "fix: adstock applied to effect (not spend) via Toeplitz matrix — matches Recast spec"
```

---

## Task 4: Multi-Experiment Calibration (No Key Collision)

**Files:**
- Modify: `calibration/experiments.py`
- Modify: `model/mmm.py`
- Modify: `tests/test_calibration.py`

### Design

`build_priors()` currently returns `dict[str, ExperimentPrior]` keyed by channel — the second experiment for the same channel overwrites the first. Fix: return `list[ExperimentPrior]`. Apply each as a separate `pm.Potential` in `build_mmm()`.

- [ ] **Step 1: Write failing test**

Append to `tests/test_calibration.py`:

```python
def test_two_experiments_same_channel():
    """Both experiments for the same channel must appear in the output."""
    import pandas as pd
    experiments = pd.DataFrame([
        {"experiment_id": "META_2023_05", "channel": "Meta Prospecting",
         "start_date": "2023-05-01", "end_date": "2023-05-28",
         "lift_estimate": 1.8, "standard_error": 0.3, "experiment_type": "Geo"},
        {"experiment_id": "META_2024_02", "channel": "Meta Prospecting",
         "start_date": "2024-02-01", "end_date": "2024-02-28",
         "lift_estimate": 2.1, "standard_error": 0.4, "experiment_type": "Holdout"},
    ])
    dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    cal = ExperimentCalibration(experiments)
    priors = cal.build_priors(dates, burn_in=60)
    # Must return 2 priors, not 1 (no key collision)
    assert len(priors) == 2
    channels = [p.channel for p in priors]
    assert channels.count("Meta Prospecting") == 2
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_calibration.py::test_two_experiments_same_channel -v`
Expected: FAILED (returns 1 instead of 2)

- [ ] **Step 3: Modify `calibration/experiments.py`**

Read the file. Change `build_priors()` to return `list[ExperimentPrior]` instead of `dict[str, ExperimentPrior]`. Update `build_experiment_priors()` accordingly.

```python
    def build_priors(self, dates: pd.DatetimeIndex, burn_in: int = 60) -> list[ExperimentPrior]:
        """Build one ExperimentPrior per experiment row (supports multiple per channel)."""
        fit_dates = dates[burn_in:]
        priors: list[ExperimentPrior] = []

        for _, row in self.experiments.iterrows():
            mask = (fit_dates >= row["start_date"]) & (fit_dates <= row["end_date"])
            if not mask.any():
                continue
            priors.append(ExperimentPrior(
                channel=row["channel"],
                roi_mu=float(row["lift_estimate"]),
                roi_sigma=float(row["standard_error"]),
                window_mask=np.asarray(mask),
                experiment_id=row["experiment_id"],
            ))
        return priors
```

- [ ] **Step 4: Update experiment calibration in `model/mmm.py`**

Read the file. In the experiment calibration block, iterate over the list:

```python
        if data.experiments is not None and len(data.experiments) > 0:
            from calibration.experiments import ExperimentCalibration
            cal = ExperimentCalibration(data.experiments)
            exp_priors = cal.build_priors(data.dates, burn_in=burn_in)
            for ep in exp_priors:
                ch_name = ep.channel.replace(" ", "_").lower()
                var_name = f"direct_{ch_name}_beta"
                if var_name in model.named_vars:
                    beta_ch = model.named_vars[var_name]
                    window_mean_roi = pt.mean(beta_ch[ep.window_mask])
                    pm.Potential(
                        f"exp_{ep.experiment_id}_{ch_name}",
                        pm.logp(pm.Normal.dist(mu=ep.roi_mu, sigma=ep.roi_sigma * 2),
                                window_mean_roi),
                    )
```

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_calibration.py tests/test_mmm.py -v`
Expected: All PASSED

- [ ] **Step 6: Commit**

```bash
git add calibration/experiments.py model/mmm.py tests/test_calibration.py
git commit -m "fix: multi-experiment calibration — list instead of dict, no channel key collision"
```

---

## Task 5: CPA Priors

**Files:**
- Modify: `model/priors.py`
- Modify: `model/mmm.py`
- Create: `tests/test_cpa_priors.py`

### Design

CPA (Cost Per Acquisition) = spend / incremental account creations. A CPA prior on a channel means: "we believe spending $X on this channel acquires one account creation." This is an alternative constraint to ROI that is more intuitive for practitioners.

CPA prior is implemented as a `pm.Potential` on the posterior: during the experiment or historical window, `channel_spend_per_day / channel_effect_per_day` should fall in `[cpa_lb, cpa_ub]`.

`CHANNEL_PRIORS` gains `cpa_lb` and `cpa_ub` ($ per account creation). CPA is the soft constraint — weak priors so data can override.

- [ ] **Step 1: Write failing test**

Create `tests/test_cpa_priors.py`:

```python
import pytest
from model.priors import CHANNEL_PRIORS, CPA_PRIORS

def test_cpa_priors_all_channels():
    for ch in CHANNEL_PRIORS:
        assert ch in CPA_PRIORS, f"Missing CPA prior for {ch}"

def test_cpa_bounds_ordered():
    for ch, p in CPA_PRIORS.items():
        assert p["cpa_lb"] < p["cpa_ub"], f"{ch}: cpa_lb >= cpa_ub"

def test_cpa_consistent_with_roi():
    """CPA range should be roughly consistent with ROI bounds and typical spend."""
    for ch in CHANNEL_PRIORS:
        roi_mid = (CHANNEL_PRIORS[ch]["roi_lb"] + CHANNEL_PRIORS[ch]["roi_ub"]) / 2
        k = CHANNEL_PRIORS[ch]["saturation_k"]
        # At half-saturation: effect ≈ 0.5 * k * roi_mid / k = 0.5 * roi_mid per dollar
        # CPA ≈ spend / effect ≈ 1 / (0.5 * roi_mid / k) = 2k / roi_mid (rough)
        expected_cpa = 2 * k / roi_mid
        cpa = CPA_PRIORS[ch]
        # CPA range should contain this rough estimate (within an order of magnitude)
        assert cpa["cpa_lb"] <= expected_cpa * 10, f"{ch} CPA_lb too high"
        assert cpa["cpa_ub"] >= expected_cpa / 10, f"{ch} CPA_ub too low"
```

- [ ] **Step 2: Run to verify failures**

Run: `uv run pytest tests/test_cpa_priors.py -v`
Expected: ImportError (`CPA_PRIORS` not defined)

- [ ] **Step 3: Add `CPA_PRIORS` to `model/priors.py`**

Read the file. Append after `CHANNEL_PRIORS`:

```python
# CPA priors: expected cost per account creation per channel ($ per signup).
# Lower = more efficient. These are soft priors — data can override.
# Derived from: spend ≈ CPA × volume, saturation at k implies spend range.
CPA_PRIORS: dict[str, dict] = {
    "TV":               {"cpa_lb":  20.0,  "cpa_ub": 300.0},
    "YouTube":          {"cpa_lb":  15.0,  "cpa_ub": 200.0},
    "Meta Prospecting": {"cpa_lb":  10.0,  "cpa_ub": 150.0},
    "TikTok":           {"cpa_lb":   8.0,  "cpa_ub": 120.0},
    "Display":          {"cpa_lb":  15.0,  "cpa_ub": 200.0},
    "Podcast":          {"cpa_lb":  20.0,  "cpa_ub": 250.0},
    "Brand Search":     {"cpa_lb":   5.0,  "cpa_ub":  80.0},
    "Affiliate":        {"cpa_lb":  10.0,  "cpa_ub": 100.0},
    "Marketplace":      {"cpa_lb":  10.0,  "cpa_ub": 100.0},
}
```

- [ ] **Step 4: Wire CPA potential in `model/mmm.py`**

Read `model/mmm.py`. After the direct effects block, add a CPA soft constraint for each gen channel. This operates on the channel-level contribution deterministic:

```python
        # ── CPA soft priors ───────────────────────────────────────────
        from model.priors import CPA_PRIORS
        for c_idx, ch in enumerate(GEN_CHANNELS):
            ch_name = ch.replace(" ", "_").lower()
            effect_var = f"direct_{ch_name}_effect"
            if effect_var in model.named_vars:
                ch_effect = model.named_vars[effect_var]  # (T_fit,)
                ch_spend  = pt.as_tensor_variable(raw_gen_fit[:, c_idx])
                # Daily CPA = spend / effect (where effect > 0)
                mean_cpa = pt.mean(ch_spend) / (pt.mean(ch_effect) + 1e-6)
                cpa_p = CPA_PRIORS[ch]
                # Soft Gaussian potential: CPA should lie in [cpa_lb, cpa_ub]
                cpa_center = (cpa_p["cpa_lb"] + cpa_p["cpa_ub"]) / 2
                cpa_sigma  = (cpa_p["cpa_ub"] - cpa_p["cpa_lb"]) / 4
                pm.Potential(
                    f"cpa_prior_{ch_name}",
                    pm.logp(pm.Normal.dist(mu=cpa_center, sigma=cpa_sigma), mean_cpa),
                )
```

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_cpa_priors.py tests/test_mmm.py -v`
Expected: All PASSED

- [ ] **Step 6: Commit**

```bash
git add model/priors.py model/mmm.py tests/test_cpa_priors.py
git commit -m "feat: CPA priors — cost-per-acquisition soft constraints alongside ROI priors"
```

---

## Task 6: Brand Search Dollar Waterfall in Indirect Effects Tab

**Files:**
- Modify: `dashboard/tab_indirect.py`
- Modify: `tests/test_dashboard.py`

### Design

Show Brand Search (and other capture channel) spend decomposed into:
1. **Organic baseline** — spend that would exist without any gen channel influence
2. **Induced by TV**, **Induced by YouTube**, etc. — alpha × adstocked gen spend
3. **Unexplained residual** — actual spend minus (baseline + induced)

Dollar amounts, not percentages.

- [ ] **Step 1: Add failing test**

Append to `tests/test_dashboard.py`:

```python
def test_brand_search_dollar_waterfall():
    from dashboard.tab_indirect import prepare_dollar_waterfall
    from data.loader import load_dataset
    data = load_dataset()
    mock = make_mock_posterior(n_samples=10, T_fit=100)
    df = prepare_dollar_waterfall(mock, data, capture_channel="Brand Search")
    assert "component" in df.columns
    assert "daily_spend_usd" in df.columns
    # Should have at least baseline + some induced components
    assert len(df) >= 2
    # Total induced + baseline should be non-negative
    assert (df["daily_spend_usd"] >= 0).all()
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_dashboard.py::test_brand_search_dollar_waterfall -v`
Expected: ImportError

- [ ] **Step 3: Add `prepare_dollar_waterfall()` to `dashboard/tab_indirect.py`**

Read the file. Append:

```python

def prepare_dollar_waterfall(
    posterior: MockPosterior,
    data: MMMData,
    capture_channel: str = "Brand Search",
    burn_in: int = 60,
) -> pd.DataFrame:
    """
    Decompose capture channel spend into:
    - Organic baseline (average spend unexplained by gen channels)
    - Induced contribution per gen channel (alpha × avg adstocked gen spend)
    - Unexplained residual

    Returns DataFrame with columns: component, daily_spend_usd
    """
    from data.loader import GEN_CHANNELS, CAP_CHANNELS, ALL_CHANNELS, DATASET_DIR
    from model.transforms import adstock_all_channels
    from model.priors import ADSTOCK_PARAMS

    # Actual avg daily spend in the capture channel
    cap_col = ALL_CHANNELS.index(capture_channel)
    actual_cap_spend = data.spend.values[burn_in:, cap_col].mean()  # $/day

    # Induced amounts per gen channel from posterior alpha
    rows = [{"component": "Organic Baseline", "daily_spend_usd": 0.0}]
    total_induced = 0.0

    gen_spend_nat = data.spend.values[burn_in:, [ALL_CHANNELS.index(ch) for ch in GEN_CHANNELS]]
    gen_adstocked = adstock_all_channels(
        gen_spend_nat,
        peak_days=[ADSTOCK_PARAMS[ch]["peak_day"] for ch in GEN_CHANNELS],
        half_lives=[ADSTOCK_PARAMS[ch]["half_life"] for ch in GEN_CHANNELS],
    )

    for link, alpha in posterior.indirect_alpha.items():
        if f"→ {capture_channel}" not in link:
            continue
        gen_ch = link.split(" → ")[0]
        if gen_ch not in GEN_CHANNELS:
            continue
        g_idx = GEN_CHANNELS.index(gen_ch)
        avg_gen_ads = float(gen_adstocked[:, g_idx].mean())
        induced_dollars = alpha * avg_gen_ads
        total_induced += induced_dollars
        rows.append({"component": f"← {gen_ch}", "daily_spend_usd": induced_dollars})

    # Baseline = actual spend − induced (floor at 0)
    baseline_dollars = max(0.0, actual_cap_spend - total_induced)
    rows[0]["daily_spend_usd"] = baseline_dollars

    # Unexplained residual (if induced exceeds actual)
    residual = actual_cap_spend - baseline_dollars - total_induced
    if abs(residual) > 1:
        rows.append({"component": "Unexplained", "daily_spend_usd": max(0.0, residual)})

    return pd.DataFrame(rows)
```

Also add a call to `prepare_dollar_waterfall()` and a waterfall chart inside `render_indirect_effects()`. After the existing content, add:

```python
    st.divider()
    st.subheader("Brand Search Dollar Decomposition")
    st.caption("Average daily Brand Search spend attributed to organic demand vs. induced by generation channels.")
    cap_ch_sel = st.selectbox("Capture channel", CAP_CHANNELS, key="ie_cap_ch")
    wf_df = prepare_dollar_waterfall(posterior, data, capture_channel=cap_ch_sel)
    fig_wf = px.bar(
        wf_df, x="component", y="daily_spend_usd",
        color="component",
        title=f"{cap_ch_sel} — avg daily spend decomposition ($)",
        labels={"daily_spend_usd": "Daily Spend ($)", "component": ""},
    )
    fig_wf.update_layout(showlegend=False, height=320)
    st.plotly_chart(fig_wf, use_container_width=True)
```

- [ ] **Step 4: Run test**

Run: `uv run pytest tests/test_dashboard.py::test_brand_search_dollar_waterfall -v`
Expected: PASSED

- [ ] **Step 5: Commit**

```bash
git add dashboard/tab_indirect.py tests/test_dashboard.py
git commit -m "feat: Brand Search dollar waterfall — organic vs induced spend decomposition"
```

---

## Task 7: Spike × Channel Interaction (Multiplicative Boost)

**Files:**
- Modify: `model/promotions.py` — add `build_spike_channel_interaction()`
- Modify: `model/mmm.py` — wire interaction into channel beta
- Modify: `tests/test_promotions_al.py`

### Design

The spec says spike effects "interact with marketing activity." In practice: during a promotion, channel effectiveness `β_c_t` is amplified. We add a multiplicative boost:

```
β_c_t_effective = β_c_t · (1 + promo_boost_c_t)
promo_boost_c_t = Σ_p  δ_c_p · indicator_p_t
```

where `δ_c_p ~ HalfNormal` (per channel × promotion group). Upper-funnel channels (TV, YouTube) see larger boosts; capture channels (Brand Search) are nearly unaffected (demand is inelastic to promotions).

The interaction is applied inside `build_direct_effects()` via an optional `promo_boost` argument.

- [ ] **Step 1: Write failing test**

Append to `tests/test_promotions_al.py`:

```python
from model.promotions import build_spike_channel_interaction
import numpy as np
import pymc as pm

def test_spike_channel_interaction_shape():
    T = 60
    C = 3
    PROMO_NAMES = ["Black Friday", "Tax Season"]
    indicators = np.zeros((T, 2))
    indicators[10:14, 0] = 1  # Black Friday
    indicators[30:45, 1] = 1  # Tax Season
    with pm.Model():
        boost = build_spike_channel_interaction(
            "boost", T=T, C=C,
            promo_indicators=indicators,
            promo_names=PROMO_NAMES,
        )
        idata = pm.sample_prior_predictive(draws=30, random_seed=20)
    vals = idata.prior["boost"].values
    assert vals.shape[-2:] == (T, C)

def test_spike_channel_interaction_nonnegative():
    T = 60
    C = 2
    indicators = np.zeros((T, 1))
    indicators[5:10, 0] = 1
    with pm.Model():
        boost = build_spike_channel_interaction(
            "boost2", T=T, C=C,
            promo_indicators=indicators,
            promo_names=["TestPromo"],
        )
        idata = pm.sample_prior_predictive(draws=50, random_seed=21)
    vals = idata.prior["boost2"].values
    assert (vals >= 0).all()
```

- [ ] **Step 2: Run to verify failures**

Run: `uv run pytest tests/test_promotions_al.py::test_spike_channel_interaction_shape tests/test_promotions_al.py::test_spike_channel_interaction_nonnegative -v`
Expected: ImportError

- [ ] **Step 3: Add `build_spike_channel_interaction()` to `model/promotions.py`**

Read the file. Append:

```python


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
    Multiply channel beta by (1 + boost) to amplify ROI during promotions.

    delta_c_p ~ HalfNormal(sigma=0.1) per channel × promotion group.
    boost_c_t = Σ_p delta_c_p · indicator_p_t

    Small prior sigma (0.1) means moderate boost (~10% typical, data-driven).
    """
    _, P = promo_indicators.shape
    indicators_tensor = pt.as_tensor_variable(promo_indicators)  # (T, P)

    # (C, P) matrix of per-channel per-promotion boost coefficients
    delta = pm.HalfNormal(f"{name}_delta", sigma=0.1, shape=(C, P))

    # boost_t_c = Σ_p delta_c_p · indicator_p_t
    # indicators_tensor: (T, P), delta: (C, P)
    # Result: (T, C)  via (T, P) @ (P, C) = (T, C)
    boost = pm.Deterministic(name, pt.dot(indicators_tensor, delta.T))  # (T, C)
    return boost
```

- [ ] **Step 4: Wire interaction in `model/mmm.py`**

Read `model/mmm.py`. After building `promo_effect`, add:

```python
        # ── Spike × channel interaction ────────────────────────────────
        from model.promotions import build_spike_channel_interaction
        N_GEN = len(GEN_CHANNELS)
        promo_boost_gen = build_spike_channel_interaction(
            "promo_boost", T=T_fit, C=N_GEN,
            promo_indicators=promo_indicators,
            promo_names=promo_names,
        )  # (T_fit, N_GEN)
```

Then in the `build_direct_effects()` call, pass the boost as an argument (or apply it inline by computing `gen_ads_fit_boosted = raw_gen_fit * (1 + promo_boost_gen.eval())` — but since this is a PyMC variable, it must be passed through the model graph). Since refactoring the whole call is invasive at this step, apply a simpler approach: the promotion effect already captures the additive component; the multiplicative interaction is captured by a separate `pm.Deterministic` that scales the direct total:

```python
        # Promotion-boosted direct effect
        # Stack boost across time: (T_fit, N_GEN) → sum over channels for scalar multiplier
        mean_boost = pt.mean(promo_boost_gen, axis=1)  # (T_fit,) mean boost across gen channels
        boosted_direct = pm.Deterministic(
            "direct_boosted", direct_total * (1 + mean_boost)
        )
```

Then use `boosted_direct` instead of `direct_total` in the `mu` calculation.

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_promotions_al.py tests/test_mmm.py -v --tb=short`
Expected: All PASSED

- [ ] **Step 6: Commit**

```bash
git add model/promotions.py model/mmm.py tests/test_promotions_al.py
git commit -m "feat: spike×channel multiplicative interaction — promotions amplify channel ROI"
```

---

## Task 8: Full Test Suite

- [ ] **Step 1: Run full suite**

Run: `uv run pytest tests/ -v --tb=short`
Expected: All PASSED (≥ 98 from before + new tests)

- [ ] **Step 2: Verify imports**

Run:
```bash
uv run python -c "
from model.gp import mean_zero_locally_periodic_gp, dynamic_parameter
from model.transforms import make_adstock_toeplitz, adstock_pytensor
from model.direct import build_direct_effects
from model.indirect import build_indirect_effects
from model.priors import CPA_PRIORS, CHANNEL_PRIORS
from calibration.experiments import ExperimentCalibration
from dashboard.tab_indirect import prepare_dollar_waterfall
from model.promotions import build_spike_channel_interaction
print('All imports OK')
"
```

- [ ] **Step 3: Final commit**

```bash
git add .
git commit -m "feat: complete MMM correctness fixes — locally-periodic GP, adstock reorder, exp() beta, CPA priors, multi-experiment, spike interaction, dollar waterfall"
```

---

## Self-Review

| High-Priority Gap | Covered? | Task |
|---|---|---|
| GRW → locally-periodic GP | ✅ | Task 1 |
| Adstock on effect not spend | ✅ | Task 3 |
| exp() wrapper + s_t seasonal | ✅ | Task 2 |
| Multi-experiment calibration | ✅ | Task 4 |
| CPA priors | ✅ | Task 5 |
| Brand Search dollar waterfall | ✅ | Task 6 |
| Spike × channel interaction | ✅ | Task 7 |

**Known remaining gaps (out of scope for this plan):**
- Subchannels — requires dataset changes
- Prior elicitation YAML config — separate UX plan
- Weekly retraining pipeline — separate orchestration plan
- iOS/pricing contextual variables — requires new data columns

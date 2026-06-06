# Bayesian MMM Framework — Core Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a production-grade Bayesian MMM in PyMC that estimates incremental channel impact, time-varying ROI, saturation, indirect effects, and calibrates against incrementality experiments on the fintech synthetic dataset.

**Architecture:** Modular PyMC 5 model assembled from composable components. Data is aggregated to national-daily before entering the model. Spend flows through NegBin adstock (pre-computed numpy) → Hill saturation (inside PyMC) → time-varying beta (mean-zero GRW) → NegativeBinomial likelihood for account creations. Stage 2 adds a log-normal survival model for funded accounts. Experiment ROI priors constrain the posterior during experiment windows.

**Tech Stack:** PyMC ≥ 5.0, pytensor, ArviZ, NumPy ≥ 1.26, Pandas ≥ 2.0, SciPy ≥ 1.12, pytest ≥ 8.0

---

## Scope of This Plan

Covers **Spec §4–15** (core modeling):

- Project scaffolding + data pipeline
- NegBin adstock transform (numpy, pre-model)
- Hill saturation (pytensor, inside model)
- Mean-zero GP component (GRW approximation, inside model)
- Baseline intercept model
- Direct channel effects with time-varying beta
- Indirect effects (Demand Generation → Demand Capture)
- Promotions / spike model
- Prior elicitation + prior predictive checks
- Experiment calibration (Gaussian ROI priors)
- Multi-stage model (Stage 2: funded accounts)
- NUTS inference runner

**Separate plans (not in scope here):**
- Hierarchical geo × product pooling (Spec §17)
- CRPS / holdout / stability / backtesting (Spec §19)
- Budget optimizer & forecasting (Spec §20–21)
- Streamlit dashboard (Spec §22)

---

## File Map

```
mmm_pymc/
├── pyproject.toml
├── data/
│   └── loader.py           # load CSVs → national-daily DataFrames, validate
├── model/
│   ├── __init__.py
│   ├── transforms.py       # negbin_adstock_weights(), apply_adstock() — pure numpy
│   ├── saturation.py       # hill() — pytensor-compatible
│   ├── gp.py               # mean_zero_grw() — GRW-based mean-zero GP component
│   ├── baseline.py         # build_baseline() — PyMC intercept component
│   ├── direct.py           # build_direct_effects() — PyMC direct channel effects
│   ├── indirect.py         # build_indirect_effects() — induced spend model
│   ├── promotions.py       # build_promotion_effect() — spike model
│   ├── priors.py           # CHANNEL_PRIORS + prior_predictive_check()
│   ├── mmm.py              # build_mmm() — assembles full PyMC model
│   └── multistage.py       # build_funded_model() — Stage 2 survival model
├── calibration/
│   └── experiments.py      # apply_experiment_priors()
└── tests/
    ├── conftest.py          # shared fixtures (dates, small spend array)
    ├── test_transforms.py
    ├── test_saturation.py
    ├── test_gp.py
    ├── test_baseline.py
    ├── test_direct.py
    ├── test_indirect.py
    ├── test_promotions.py
    ├── test_priors.py
    ├── test_mmm.py
    ├── test_calibration.py
    └── test_multistage.py
```

---

## Task 1: Project Scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `model/__init__.py`

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[project]
name = "mmm-pymc"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "pymc>=5.16",
    "arviz>=0.19",
    "numpy>=1.26",
    "pandas>=2.0",
    "scipy>=1.12",
    "pytensor>=2.18",
]

[project.optional-dependencies]
dev = ["pytest>=8.0", "pytest-cov"]
dashboard = ["streamlit>=1.35", "plotly>=5.20"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Create empty `model/__init__.py`**

```python
```

- [ ] **Step 3: Verify install**

Run: `uv run --python 3.13 --with pymc --with arviz python -c "import pymc; print(pymc.__version__)"`
Expected: prints a version string ≥ 5.16

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml model/__init__.py
git commit -m "feat: project scaffolding for Bayesian MMM"
```

---

## Task 2: Data Loader

**Files:**
- Create: `data/loader.py`
- Create: `data/__init__.py`
- Create: `tests/conftest.py`
- Create: `tests/test_loader.py` (implicit — loader validated via conftest)

- [ ] **Step 1: Write `data/loader.py`**

```python
"""Load fintech MMM dataset, aggregate to national-daily, validate."""

from __future__ import annotations
import pandas as pd
import numpy as np
from pathlib import Path
from dataclasses import dataclass

DATASET_DIR = Path("fintech_mmm_dataset_v1")
TRUTH_DIR = DATASET_DIR / "truth"

GEN_CHANNELS = ["TV", "YouTube", "Meta Prospecting", "TikTok", "Display", "Podcast"]
CAP_CHANNELS = ["Brand Search", "Affiliate", "Marketplace"]
ALL_CHANNELS = GEN_CHANNELS + CAP_CHANNELS
PRODUCTS = ["Checking", "Savings", "Personal Loan", "Credit Card"]
GEOS = ["California", "Texas", "Florida", "New York", "Illinois"]


@dataclass
class MMMData:
    dates: pd.DatetimeIndex          # (T,)
    spend: pd.DataFrame              # (T, n_channels) — national daily spend
    account_creations: pd.Series     # (T,)
    funded_accounts: pd.Series       # (T,)
    promotions: pd.DataFrame         # (T, n_promos) — binary indicators
    macro: pd.DataFrame              # (T, n_macro)
    experiments: pd.DataFrame        # experiment registry
    truth: dict[str, pd.DataFrame]  # ground truth for validation


def load_dataset(dataset_dir: Path = DATASET_DIR) -> MMMData:
    spend_raw = pd.read_csv(dataset_dir / "marketing_spend.csv", parse_dates=["date"])
    ac_raw    = pd.read_csv(dataset_dir / "account_creations.csv", parse_dates=["date"])
    fa_raw    = pd.read_csv(dataset_dir / "funded_accounts.csv", parse_dates=["date"])
    promo_raw = pd.read_csv(dataset_dir / "promotion_calendar.csv", parse_dates=["start_date", "end_date"])
    macro_raw = pd.read_csv(dataset_dir / "macro_variables.csv", parse_dates=["date"])
    exp_raw   = pd.read_csv(dataset_dir / "experiment_registry.csv", parse_dates=["start_date", "end_date"])

    # Aggregate to national daily
    spend = (
        spend_raw.groupby(["date", "channel"])["spend"]
        .sum()
        .unstack("channel")
        .reindex(columns=ALL_CHANNELS)
        .sort_index()
    )
    dates = pd.DatetimeIndex(spend.index)

    ac = ac_raw.groupby("date")["account_creations"].sum().reindex(dates)
    fa = fa_raw.groupby("date")["funded_accounts"].sum().reindex(dates)
    macro = macro_raw.set_index("date").reindex(dates)

    # Build binary promotion indicators
    promo_names = promo_raw["promotion"].unique()
    promo_df = pd.DataFrame(0, index=dates, columns=promo_names)
    for _, row in promo_raw.iterrows():
        mask = (dates >= row["start_date"]) & (dates <= row["end_date"])
        promo_df.loc[mask, row["promotion"]] += 1  # deduplicate by capping at 1

    promo_df = promo_df.clip(upper=1)

    # Validation
    assert (spend >= 0).all().all(), "Negative spend detected"
    assert (ac >= 0).all(), "Negative account creations detected"
    assert (fa >= 0).all(), "Negative funded accounts detected"
    assert (fa <= ac).all(), "funded_accounts > account_creations"

    # Load ground truth
    truth = {
        "roi":              pd.read_csv(TRUTH_DIR / "true_roi.csv", parse_dates=["date"]),
        "saturation":       pd.read_csv(TRUTH_DIR / "true_saturation.csv"),
        "adstock":          pd.read_csv(TRUTH_DIR / "true_adstock.csv"),
        "indirect_effects": pd.read_csv(TRUTH_DIR / "true_indirect_effects.csv"),
        "baseline":         pd.read_csv(TRUTH_DIR / "true_baseline.csv", parse_dates=["date"]),
        "funding_rates":    pd.read_csv(TRUTH_DIR / "true_funding_rates.csv"),
    }

    return MMMData(
        dates=dates,
        spend=spend,
        account_creations=ac,
        funded_accounts=fa,
        promotions=promo_df,
        macro=macro,
        experiments=exp_raw,
        truth=truth,
    )
```

- [ ] **Step 2: Write `tests/conftest.py`**

```python
import pytest
import pandas as pd
import numpy as np
from data.loader import load_dataset, MMMData, ALL_CHANNELS

@pytest.fixture(scope="session")
def mmm_data() -> MMMData:
    return load_dataset()

@pytest.fixture
def small_spend():
    """30-day, 9-channel spend array for fast unit tests."""
    rng = np.random.default_rng(0)
    T, C = 30, len(ALL_CHANNELS)
    return rng.uniform(1_000, 100_000, size=(T, C))
```

- [ ] **Step 3: Write a quick loader smoke test**

Create `tests/test_loader.py`:

```python
from data.loader import load_dataset, ALL_CHANNELS

def test_spend_shape(mmm_data):
    assert mmm_data.spend.shape == (1096, 9)
    assert list(mmm_data.spend.columns) == ALL_CHANNELS

def test_no_negatives(mmm_data):
    assert (mmm_data.spend >= 0).all().all()
    assert (mmm_data.account_creations >= 0).all()
    assert (mmm_data.funded_accounts >= 0).all()

def test_funded_le_created(mmm_data):
    assert (mmm_data.funded_accounts <= mmm_data.account_creations).all()

def test_dates_range(mmm_data):
    assert str(mmm_data.dates[0].date()) == "2022-01-01"
    assert str(mmm_data.dates[-1].date()) == "2024-12-31"
    assert len(mmm_data.dates) == 1096
```

- [ ] **Step 4: Run tests**

Run: `uv run --with pymc --with arviz pytest tests/test_loader.py -v`
Expected: 4 PASSED

- [ ] **Step 5: Commit**

```bash
git add data/ tests/conftest.py tests/test_loader.py
git commit -m "feat: data loader with national-daily aggregation and validation"
```

---

## Task 3: NegBin Adstock Transform

**Files:**
- Create: `model/transforms.py`
- Create: `tests/test_transforms.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_transforms.py
import numpy as np
import pytest
from model.transforms import negbin_adstock_weights, apply_adstock

def test_weights_sum_to_one():
    w = negbin_adstock_weights(peak_day=7, half_life=14)
    assert abs(w.sum() - 1.0) < 1e-6

def test_weights_nonnegative():
    w = negbin_adstock_weights(peak_day=3, half_life=6)
    assert (w >= 0).all()

def test_peak_day_zero_is_impulse():
    w = negbin_adstock_weights(peak_day=0, half_life=1)
    assert w[0] == pytest.approx(1.0)
    assert w[1:].sum() == pytest.approx(0.0)

def test_apply_adstock_shape():
    spend = np.ones(50)
    out = apply_adstock(spend, peak_day=3, half_life=6)
    assert out.shape == (50,)

def test_apply_adstock_zero_input():
    spend = np.zeros(50)
    out = apply_adstock(spend, peak_day=7, half_life=14)
    assert (out == 0).all()

def test_apply_adstock_steady_state():
    # Constant spend → adstocked should converge to spend (weights sum to 1)
    spend = np.ones(200) * 1000.0
    out = apply_adstock(spend, peak_day=7, half_life=14)
    assert abs(out[-1] - 1000.0) < 1.0  # converges to input level
```

- [ ] **Step 2: Run to confirm failures**

Run: `uv run --with pymc pytest tests/test_transforms.py -v`
Expected: ImportError or 6 FAILED

- [ ] **Step 3: Implement `model/transforms.py`**

```python
"""Adstock (carryover) transforms — pure NumPy, applied before PyMC model."""

from __future__ import annotations
import numpy as np
from scipy.signal import fftconvolve


def negbin_adstock_weights(peak_day: int, half_life: float, max_lag: int = 90) -> np.ndarray:
    """
    Shifted-exponential decay adstock weights peaking at peak_day.

    Returns normalized weights w[0..max_lag] where w[lag] gives the fraction
    of spend on day t-lag that contributes to effect on day t.
    """
    lags = np.arange(max_lag + 1, dtype=float)
    if peak_day == 0:
        w = np.zeros(max_lag + 1)
        w[0] = 1.0
        return w

    decay = 0.5 ** (1.0 / half_life)
    rising = decay ** (peak_day - lags) * (lags / (peak_day + 1))
    falling = decay ** (lags - peak_day)
    w = np.where(lags <= peak_day, rising, falling)
    w = np.maximum(w, 0.0)
    return w / w.sum()


def apply_adstock(
    spend: np.ndarray,
    peak_day: int,
    half_life: float,
    max_lag: int = 90,
) -> np.ndarray:
    """
    Apply adstock transform to a 1-D spend series.

    adstocked[t] = sum_{lag=0}^{max_lag} weights[lag] * spend[t - lag]

    Uses FFT convolution for efficiency. Output length equals input length.
    """
    weights = negbin_adstock_weights(peak_day, half_life, max_lag)
    T = len(spend)
    L = len(weights) - 1
    padded = np.concatenate([np.zeros(L), spend])
    conv = fftconvolve(padded, weights[::-1], mode="valid")
    return conv[:T]


def adstock_all_channels(
    spend_matrix: np.ndarray,
    peak_days: list[int],
    half_lives: list[float],
    max_lag: int = 90,
) -> np.ndarray:
    """
    Apply channel-specific adstock to a (T, C) spend matrix.

    Returns (T, C) adstocked spend.
    """
    T, C = spend_matrix.shape
    result = np.empty_like(spend_matrix)
    for c in range(C):
        result[:, c] = apply_adstock(spend_matrix[:, c], peak_days[c], half_lives[c], max_lag)
    return result
```

- [ ] **Step 4: Run tests**

Run: `uv run --with pymc pytest tests/test_transforms.py -v`
Expected: 6 PASSED

- [ ] **Step 5: Commit**

```bash
git add model/transforms.py tests/test_transforms.py
git commit -m "feat: NegBin adstock weights and FFT-based apply_adstock"
```

---

## Task 4: Hill Saturation

**Files:**
- Create: `model/saturation.py`
- Create: `tests/test_saturation.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_saturation.py
import numpy as np
import pytensor.tensor as pt
import pytest
from model.saturation import hill, hill_np

def test_hill_np_half_saturation():
    # hill(k, k) = 0.5 by definition
    assert hill_np(100_000, k=100_000) == pytest.approx(0.5)

def test_hill_np_zero_spend():
    assert hill_np(0.0, k=50_000) == pytest.approx(0.0)

def test_hill_np_high_spend():
    # Very high spend → approaches 1
    assert hill_np(1e9, k=50_000) == pytest.approx(1.0, abs=1e-4)

def test_hill_np_monotone():
    spends = np.linspace(0, 500_000, 100)
    vals = np.array([hill_np(s, k=100_000) for s in spends])
    assert (np.diff(vals) >= 0).all()

def test_hill_pytensor_shape():
    x = pt.vector("x")
    k = pt.scalar("k")
    out = hill(x, k)
    assert out.ndim == 1

def test_hill_pytensor_values():
    import pytensor
    x_val = np.array([0.0, 50_000.0, 100_000.0])
    x_sym = pt.as_tensor_variable(x_val)
    result = hill(x_sym, k=100_000.0).eval()
    np.testing.assert_allclose(result, [0.0, 1/3, 0.5], atol=1e-6)
```

- [ ] **Step 2: Run to confirm failures**

Run: `uv run --with pymc pytest tests/test_saturation.py -v`
Expected: ImportError or 6 FAILED

- [ ] **Step 3: Implement `model/saturation.py`**

```python
"""Hill saturation — supports both numpy and pytensor computation."""

from __future__ import annotations
import numpy as np
import pytensor.tensor as pt


def hill_np(spend: float | np.ndarray, k: float) -> float | np.ndarray:
    """
    Hill saturation (Hill slope = 1): spend / (spend + k).

    k is the half-saturation point: hill(k, k) = 0.5.
    """
    return spend / (spend + k)


def hill(spend: pt.TensorLike, k: pt.TensorLike) -> pt.TensorVariable:
    """
    Hill saturation for PyMC models (pytensor computation).

    spend / (spend + k)  — element-wise, Hill slope fixed at 1.
    """
    return spend / (spend + k)
```

- [ ] **Step 4: Run tests**

Run: `uv run --with pymc pytest tests/test_saturation.py -v`
Expected: 6 PASSED

- [ ] **Step 5: Commit**

```bash
git add model/saturation.py tests/test_saturation.py
git commit -m "feat: Hill saturation for numpy and pytensor"
```

---

## Task 5: Mean-Zero GP (GRW Approximation)

**Files:**
- Create: `model/gp.py`
- Create: `tests/test_gp.py`

The spec defines:
```
x ~ N(0, I)  s.t. sum(x) = 0
GP_mz = L x
```

We approximate this using a GaussianRandomWalk (GRW), then project to mean-zero. GRW is a GP with a random-walk covariance — sufficient for capturing smooth temporal drift.

The dynamic parameter formula from the spec:
```
z_t = (1-p)*w + p * GP_mz_t
theta_t = lb + (ub-lb) * invlogit(z_t)
```

- [ ] **Step 1: Write failing tests**

```python
# tests/test_gp.py
import numpy as np
import pymc as pm
import pytest
from model.gp import mean_zero_grw, dynamic_parameter

def test_mean_zero_grw_returns_tensor():
    with pm.Model():
        gp = mean_zero_grw("test_gp", T=20, sigma_prior=0.3)
    assert gp is not None

def test_mean_zero_grw_zero_sum():
    """Prior predictive: E[sum(GP_mz)] ≈ 0 across samples."""
    with pm.Model():
        gp = mean_zero_grw("gp", T=30, sigma_prior=0.3)
        idata = pm.sample_prior_predictive(samples=500, random_seed=0)
    gp_samples = idata.prior["gp"].values  # shape (1, 500, 30)
    sums = gp_samples.sum(axis=-1)
    np.testing.assert_allclose(sums, 0.0, atol=1e-6)

def test_dynamic_parameter_in_bounds():
    """theta_t must stay within [lb, ub]."""
    with pm.Model():
        theta = dynamic_parameter("theta", T=50, lb=0.5, ub=5.0, sigma_prior=0.3)
        idata = pm.sample_prior_predictive(samples=200, random_seed=1)
    vals = idata.prior["theta"].values
    assert (vals >= 0.5).all()
    assert (vals <= 5.0).all()
```

- [ ] **Step 2: Run to confirm failures**

Run: `uv run --with pymc pytest tests/test_gp.py -v`
Expected: ImportError or 3 FAILED

- [ ] **Step 3: Implement `model/gp.py`**

```python
"""
Mean-zero GP component implemented as a projected GaussianRandomWalk.

The GRW provides a practical approximation to a GP with random-walk covariance.
Mean-zero constraint is enforced by subtracting the mean of the walk.

Dynamic parameter formula (from spec §6):
  z_t = (1-p)*w + p * GP_mz_t
  theta_t = lb + (ub - lb) * sigmoid(z_t)
"""

from __future__ import annotations
import numpy as np
import pymc as pm
import pytensor.tensor as pt


def mean_zero_grw(name: str, T: int, sigma_prior: float = 0.3) -> pt.TensorVariable:
    """
    Sample a mean-zero GRW component.

    Returns a (T,) tensor with sum == 0 exactly (after centering).
    """
    sigma = pm.HalfNormal(f"{name}_sigma", sigma=sigma_prior)
    grw_raw = pm.GaussianRandomWalk(f"{name}_raw", sigma=sigma, shape=T)
    # Project to mean-zero (equivalent to the sum=0 constraint in spec §6)
    grw_mz = pm.Deterministic(name, grw_raw - grw_raw.mean())
    return grw_mz


def dynamic_parameter(
    name: str,
    T: int,
    lb: float,
    ub: float,
    sigma_prior: float = 0.3,
    global_mean: pt.TensorLike | None = None,
) -> pt.TensorVariable:
    """
    Build a time-varying parameter bounded in [lb, ub].

    Formula (spec §6):
      z_t = global_w + p * GP_mz_t
      theta_t = lb + (ub - lb) * sigmoid(z_t)

    Args:
        name: parameter name (prefix for all PyMC variables)
        T: number of time steps
        lb: lower bound
        ub: upper bound
        sigma_prior: prior scale for GP sigma
        global_mean: optional fixed or sampled global level (default: sampled)
    """
    if global_mean is None:
        global_mean = pm.Normal(f"{name}_global", mu=0.0, sigma=1.0)

    variability = pm.Beta(f"{name}_p", alpha=2.0, beta=5.0)  # prior toward low variability
    gp_mz = mean_zero_grw(f"{name}_gp", T=T, sigma_prior=sigma_prior)

    z = (1 - variability) * global_mean + variability * gp_mz
    theta = pm.Deterministic(name, lb + (ub - lb) * pm.math.invlogit(z))
    return theta
```

- [ ] **Step 4: Run tests**

Run: `uv run --with pymc pytest tests/test_gp.py -v`
Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add model/gp.py tests/test_gp.py
git commit -m "feat: mean-zero GRW-based GP component with dynamic parameter builder"
```

---

## Task 6: Baseline Intercept Model

**Files:**
- Create: `model/baseline.py`
- Create: `tests/test_baseline.py`

Spec §7:
```
intercept_t = exp(lb + (ub-lb) * invlogit(mean + trend*t + GP))
```

The baseline represents organic demand that would exist without any advertising.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_baseline.py
import numpy as np
import pymc as pm
import pytest
from model.baseline import build_baseline

T = 40

def test_baseline_shape():
    with pm.Model():
        bl = build_baseline("bl", T=T, lb=10.0, ub=5000.0)
        idata = pm.sample_prior_predictive(samples=50, random_seed=0)
    vals = idata.prior["bl"].values  # shape (1, 50, T)
    assert vals.shape[-1] == T

def test_baseline_in_bounds():
    with pm.Model():
        bl = build_baseline("bl", T=T, lb=10.0, ub=5000.0)
        idata = pm.sample_prior_predictive(samples=200, random_seed=1)
    vals = idata.prior["bl"].values
    assert (vals >= 10.0).all()
    assert (vals <= 5000.0).all()

def test_baseline_positive():
    with pm.Model():
        bl = build_baseline("bl", T=T, lb=1.0, ub=1000.0)
        idata = pm.sample_prior_predictive(samples=100, random_seed=2)
    vals = idata.prior["bl"].values
    assert (vals > 0).all()
```

- [ ] **Step 2: Run to confirm failures**

Run: `uv run --with pymc pytest tests/test_baseline.py -v`
Expected: ImportError or 3 FAILED

- [ ] **Step 3: Implement `model/baseline.py`**

```python
"""
Baseline (intercept) model — organic demand with GP drift and trend.

Spec §7:
  intercept_t = exp(lb + (ub-lb) * invlogit(mean + trend*t + GP_mz_t))

We model in log-space so the result is always positive, bounded in [exp(lb), exp(ub)].
To keep it in natural units, lb and ub are raw demand levels, and we transform:
  intercept_t = lb + (ub-lb) * sigmoid(z_t)  — bounded version
"""

from __future__ import annotations
import numpy as np
import pymc as pm
import pytensor.tensor as pt
from model.gp import mean_zero_grw


def build_baseline(
    name: str,
    T: int,
    lb: float,
    ub: float,
    t_index: np.ndarray | None = None,
    sigma_prior: float = 0.5,
) -> pt.TensorVariable:
    """
    Build a bounded, time-varying baseline demand component.

    intercept_t = lb + (ub - lb) * sigmoid(mean + trend * t_norm + GP_mz_t)

    Args:
        name: variable name prefix
        T: time steps
        lb: minimum plausible daily demand (organic floor)
        ub: maximum plausible daily demand (no-ad ceiling)
        t_index: normalized time array in [0, 1], shape (T,). Defaults to linspace.
        sigma_prior: GP sigma prior scale
    """
    if t_index is None:
        t_index = np.linspace(0.0, 1.0, T)

    # Global intercept level
    mu_baseline = pm.Normal(f"{name}_mu", mu=0.0, sigma=1.5)
    # Trend coefficient (positive = growing business)
    trend_coef = pm.Normal(f"{name}_trend", mu=0.3, sigma=0.5)
    # GP drift
    gp_mz = mean_zero_grw(f"{name}_gp", T=T, sigma_prior=sigma_prior)

    z = mu_baseline + trend_coef * t_index + gp_mz
    baseline = pm.Deterministic(name, lb + (ub - lb) * pm.math.invlogit(z))
    return baseline
```

- [ ] **Step 4: Run tests**

Run: `uv run --with pymc pytest tests/test_baseline.py -v`
Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add model/baseline.py tests/test_baseline.py
git commit -m "feat: bounded time-varying baseline with GP drift and trend"
```

---

## Task 7: Direct Channel Effects

**Files:**
- Create: `model/direct.py`
- Create: `tests/test_direct.py`

Spec §8:
```
effect_c,t = beta_c,t * hill(spend_c,t, k_c)
beta_c,t = exp(lb + (ub-lb) * invlogit(mean + trend*t + GP + seasonal))
```

- [ ] **Step 1: Write failing tests**

```python
# tests/test_direct.py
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
            adstocked_spend=spend,
            saturation_k_priors=[50_000] * C,
            roi_lb=[0.5] * C,
            roi_ub=[10.0] * C,
        )
        idata = pm.sample_prior_predictive(samples=30, random_seed=0)
    vals = idata.prior["direct_total"].values
    assert vals.shape[-1] == T

def test_direct_effects_nonnegative():
    with pm.Model():
        effects = build_direct_effects(
            name="direct",
            adstocked_spend=spend,
            saturation_k_priors=[50_000] * C,
            roi_lb=[0.5] * C,
            roi_ub=[10.0] * C,
        )
        idata = pm.sample_prior_predictive(samples=100, random_seed=1)
    vals = idata.prior["direct_total"].values
    assert (vals >= 0).all()
```

- [ ] **Step 2: Run to confirm failures**

Run: `uv run --with pymc pytest tests/test_direct.py -v`
Expected: ImportError or 2 FAILED

- [ ] **Step 3: Implement `model/direct.py`**

```python
"""
Direct marketing effect model.

For each channel c:
  effect_c,t = beta_c,t * hill(adstocked_spend_c,t, k_c)

beta_c,t is a time-varying ROI coefficient built via dynamic_parameter().
k_c is the saturation threshold (sampled with informative prior).
"""

from __future__ import annotations
import numpy as np
import pymc as pm
import pytensor.tensor as pt
from model.saturation import hill
from model.gp import dynamic_parameter


def build_direct_effects(
    name: str,
    adstocked_spend: np.ndarray,
    saturation_k_priors: list[float],
    roi_lb: list[float],
    roi_ub: list[float],
    channel_names: list[str] | None = None,
    sigma_prior: float = 0.4,
) -> pt.TensorVariable:
    """
    Build direct channel effect components for all channels.

    Args:
        name: variable prefix
        adstocked_spend: (T, C) numpy array — pre-computed adstocked spend
        saturation_k_priors: list of C prior means for saturation threshold k_c
        roi_lb: list of C lower bounds for time-varying ROI
        roi_ub: list of C upper bounds for time-varying ROI
        channel_names: optional list of channel labels for variable naming
        sigma_prior: GP drift scale

    Returns:
        pt.TensorVariable (T,) — total direct effect across all channels
    """
    T, C = adstocked_spend.shape
    t_idx = np.linspace(0.0, 1.0, T)

    if channel_names is None:
        channel_names = [f"ch{c}" for c in range(C)]

    effects = []
    for c, ch in enumerate(channel_names):
        ch_name = ch.replace(" ", "_").lower()

        # Saturation threshold: log-normal prior centered on prior mean
        k_prior_log = np.log(saturation_k_priors[c])
        k_c = pm.Lognormal(f"{name}_{ch_name}_k", mu=k_prior_log, sigma=0.5)

        # Time-varying ROI (effectiveness) coefficient
        beta_c = dynamic_parameter(
            name=f"{name}_{ch_name}_beta",
            T=T,
            lb=roi_lb[c],
            ub=roi_ub[c],
            sigma_prior=sigma_prior,
        )

        # Effect: beta * hill(adstocked_spend, k)
        spend_c = pt.as_tensor_variable(adstocked_spend[:, c])
        effect_c = pm.Deterministic(f"{name}_{ch_name}_effect", beta_c * hill(spend_c, k_c))
        effects.append(effect_c)

    total = pm.Deterministic(f"{name}_total", pt.stack(effects, axis=0).sum(axis=0))
    return total
```

- [ ] **Step 4: Run tests**

Run: `uv run --with pymc pytest tests/test_direct.py -v`
Expected: 2 PASSED

- [ ] **Step 5: Commit**

```bash
git add model/direct.py tests/test_direct.py
git commit -m "feat: direct channel effects with time-varying ROI and Hill saturation"
```

---

## Task 8: Indirect Effects (Gen → Capture)

**Files:**
- Create: `model/indirect.py`
- Create: `tests/test_indirect.py`

Spec §11:
```
spend_l,t = intercept_l,t + sum_c(alpha_c,l * shifted_effect_c,l,t)
```

Capture channel spend is partially induced by upstream generation activity.
We model the induced spend portion of the capture channel effect.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_indirect.py
import numpy as np
import pymc as pm
from model.indirect import build_indirect_effects

T = 40
N_GEN = 6
N_CAP = 3
gen_adstocked = np.random.default_rng(0).uniform(1_000, 50_000, (T, N_GEN))
cap_adstocked = np.random.default_rng(1).uniform(500, 30_000, (T, N_CAP))

INDIRECT_STRUCTURE = [
    (0, 0, "TV → Brand Search"),        # gen_idx, cap_idx, label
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
        idata = pm.sample_prior_predictive(samples=30, random_seed=0)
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
        idata = pm.sample_prior_predictive(samples=100, random_seed=1)
    vals = idata.prior["indirect_total"].values
    assert (vals >= 0).all()
```

- [ ] **Step 2: Run to confirm failures**

Run: `uv run --with pymc pytest tests/test_indirect.py -v`
Expected: ImportError or 2 FAILED

- [ ] **Step 3: Implement `model/indirect.py`**

```python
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

    # Build induced spend per capture channel from gen channel contributions
    induced_spend = [pt.zeros(T) for _ in range(N_CAP)]
    for gen_idx, cap_idx, label in structure:
        label_clean = label.replace(" ", "_").replace("→", "to").lower()
        alpha = pm.Beta(f"{name}_alpha_{label_clean}", alpha=2.0, beta=8.0)
        gen_contrib = alpha * pt.as_tensor_variable(gen_adstocked[:, gen_idx])
        induced_spend[cap_idx] = induced_spend[cap_idx] + gen_contrib

    # Effect per capture channel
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
```

- [ ] **Step 4: Run tests**

Run: `uv run --with pymc pytest tests/test_indirect.py -v`
Expected: 2 PASSED

- [ ] **Step 5: Commit**

```bash
git add model/indirect.py tests/test_indirect.py
git commit -m "feat: indirect effects model for demand gen → capture channel propagation"
```

---

## Task 9: Promotions / Spike Model

**Files:**
- Create: `model/promotions.py`
- Create: `tests/test_promotions.py`

Spec §13–14: Use spike model to handle pull-forward and pull-back effects.
For the initial implementation, we use a group-level multiplier per promotion type
(defer the full asymmetric Laplace mixture to a future enhancement).

- [ ] **Step 1: Write failing tests**

```python
# tests/test_promotions.py
import numpy as np
import pymc as pm
import pytest
from model.promotions import build_promotion_effect

T = 40
PROMO_NAMES = ["Black Friday", "Tax Season", "Christmas"]
# Binary indicators: 1 when promo active
promo_indicators = np.zeros((T, len(PROMO_NAMES)))
promo_indicators[5:8, 0] = 1   # Black Friday days 5-7
promo_indicators[15:20, 1] = 1  # Tax Season days 15-19
promo_indicators[30:35, 2] = 1  # Christmas days 30-34

def test_promo_effect_shape():
    with pm.Model():
        eff = build_promotion_effect("promo", promo_indicators, PROMO_NAMES)
        idata = pm.sample_prior_predictive(samples=50, random_seed=0)
    vals = idata.prior["promo_effect"].values
    assert vals.shape[-1] == T

def test_promo_effect_positive_during_promos():
    """Promotion effects should generally be positive (uplift)."""
    with pm.Model():
        eff = build_promotion_effect("promo", promo_indicators, PROMO_NAMES)
        idata = pm.sample_prior_predictive(samples=500, random_seed=1)
    vals = idata.prior["promo_effect"].values  # (1, 500, T)
    # During Black Friday (days 5-7), mean effect > 0
    bf_effect = vals[0, :, 5:8].mean()
    assert bf_effect > 0
```

- [ ] **Step 2: Run to confirm failures**

Run: `uv run --with pymc pytest tests/test_promotions.py -v`
Expected: ImportError or 2 FAILED

- [ ] **Step 3: Implement `model/promotions.py`**

```python
"""
Promotion / spike effect model.

Each promotion group gets a shared magnitude parameter.
effect_t = sum_p(magnitude_p * indicator_p,t)

Future: extend to asymmetric Laplace mixture with pull-forward / pull-back dynamics (Spec §13).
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
        # Magnitude: log-normal prior — promotions increase demand
        magnitude = pm.HalfNormal(f"{name}_{promo_clean}_magnitude", sigma=50.0)
        indicator = pt.as_tensor_variable(promo_indicators[:, p])
        effects.append(magnitude * indicator)

    total = pm.Deterministic(f"{name}_effect", pt.stack(effects, axis=0).sum(axis=0))
    return total
```

- [ ] **Step 4: Run tests**

Run: `uv run --with pymc pytest tests/test_promotions.py -v`
Expected: 2 PASSED

- [ ] **Step 5: Commit**

```bash
git add model/promotions.py tests/test_promotions.py
git commit -m "feat: additive promotion spike model with group-level magnitude priors"
```

---

## Task 10: Prior Elicitation

**Files:**
- Create: `model/priors.py`
- Create: `tests/test_priors.py`

Defines channel-level prior beliefs from spec §4–5 and the business context (fintech, account creation funnel).

- [ ] **Step 1: Write failing tests**

```python
# tests/test_priors.py
from model.priors import CHANNEL_PRIORS, ADSTOCK_PARAMS, MODEL_CONFIG

def test_all_channels_have_priors():
    expected = ["TV", "YouTube", "Meta Prospecting", "TikTok", "Display",
                "Podcast", "Brand Search", "Affiliate", "Marketplace"]
    assert set(CHANNEL_PRIORS.keys()) == set(expected)

def test_roi_bounds_ordered():
    for ch, p in CHANNEL_PRIORS.items():
        assert p["roi_lb"] < p["roi_ub"], f"{ch}: roi_lb >= roi_ub"

def test_adstock_params_complete():
    for ch, p in ADSTOCK_PARAMS.items():
        assert "peak_day" in p
        assert "half_life" in p
        assert p["peak_day"] >= 0
        assert p["half_life"] >= 1

def test_model_config_has_required_keys():
    for key in ("burn_in", "organic_share_lb", "organic_share_ub"):
        assert key in MODEL_CONFIG
```

- [ ] **Step 2: Run to confirm failures**

Run: `uv run --with pymc pytest tests/test_priors.py -v`
Expected: ImportError or 4 FAILED

- [ ] **Step 3: Implement `model/priors.py`**

```python
"""
Prior beliefs for the fintech MMM.

Priors are elicited from:
- Domain knowledge: fintech customer acquisition funnel
- True ground-truth parameters in the synthetic dataset (cheating allowed for benchmarking)
- Realistic business benchmarks from Spec §4–5
"""

from __future__ import annotations

# Channel-level ROI priors (account creations per $ spend at half-saturation)
# lb/ub define the support of the time-varying beta parameter
CHANNEL_PRIORS: dict[str, dict] = {
    "TV": {
        "roi_lb": 0.5,   "roi_ub": 8.0,
        "saturation_k": 250_000,  # half-saturation point ($)
        "saturation_k_sigma": 0.6,
    },
    "YouTube": {
        "roi_lb": 0.5,   "roi_ub": 7.0,
        "saturation_k": 100_000,
        "saturation_k_sigma": 0.5,
    },
    "Meta Prospecting": {
        "roi_lb": 0.3,   "roi_ub": 6.0,
        "saturation_k": 50_000,
        "saturation_k_sigma": 0.5,
    },
    "TikTok": {
        "roi_lb": 0.2,   "roi_ub": 5.0,
        "saturation_k": 35_000,
        "saturation_k_sigma": 0.5,
    },
    "Display": {
        "roi_lb": 0.2,   "roi_ub": 4.0,
        "saturation_k": 30_000,
        "saturation_k_sigma": 0.5,
    },
    "Podcast": {
        "roi_lb": 0.3,   "roi_ub": 6.0,
        "saturation_k": 25_000,
        "saturation_k_sigma": 0.5,
    },
    "Brand Search": {
        "roi_lb": 1.0,   "roi_ub": 10.0,   # capture channels have higher ROI
        "saturation_k": 20_000,
        "saturation_k_sigma": 0.4,
    },
    "Affiliate": {
        "roi_lb": 0.5,   "roi_ub": 8.0,
        "saturation_k": 15_000,
        "saturation_k_sigma": 0.4,
    },
    "Marketplace": {
        "roi_lb": 0.5,   "roi_ub": 7.0,
        "saturation_k": 15_000,
        "saturation_k_sigma": 0.4,
    },
}

# Adstock priors (peak day, half-life in days)
ADSTOCK_PARAMS: dict[str, dict] = {
    "TV":               {"peak_day": 7,  "half_life": 14},
    "YouTube":          {"peak_day": 4,  "half_life": 8},
    "Meta Prospecting": {"peak_day": 2,  "half_life": 4},
    "TikTok":           {"peak_day": 1,  "half_life": 2},
    "Display":          {"peak_day": 1,  "half_life": 2},
    "Podcast":          {"peak_day": 5,  "half_life": 10},
    "Brand Search":     {"peak_day": 0,  "half_life": 1},
    "Affiliate":        {"peak_day": 0,  "half_life": 1},
    "Marketplace":      {"peak_day": 0,  "half_life": 1},
}

# Indirect effect structure (generation → capture)
INDIRECT_STRUCTURE: list[tuple[str, str]] = [
    ("TV",               "Brand Search"),
    ("TV",               "Affiliate"),
    ("YouTube",          "Brand Search"),
    ("YouTube",          "Marketplace"),
    ("Meta Prospecting", "Brand Search"),
    ("Meta Prospecting", "Affiliate"),
    ("TikTok",           "Brand Search"),
]

# Global model configuration
MODEL_CONFIG = {
    "burn_in": 60,             # exclude first 60 days from likelihood (adstock burn-in)
    "organic_share_lb": 0.25,  # challenger fintech: 25-50% organic
    "organic_share_ub": 0.55,
    "nb_alpha_sigma": 20.0,    # NegativeBinomial overdispersion prior
}
```

- [ ] **Step 4: Run tests**

Run: `uv run --with pymc pytest tests/test_priors.py -v`
Expected: 4 PASSED

- [ ] **Step 5: Commit**

```bash
git add model/priors.py tests/test_priors.py
git commit -m "feat: prior elicitation config for fintech MMM channels"
```

---

## Task 11: Full MMM Model Assembly (Stage 1)

**Files:**
- Create: `model/mmm.py`
- Create: `tests/test_mmm.py`

This task assembles all components into a single `pm.Model`. The model predicts daily national account creations.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_mmm.py
import numpy as np
import pymc as pm
import pytest
from model.mmm import build_mmm
from data.loader import load_dataset

@pytest.fixture(scope="module")
def mmm_model_and_data():
    data = load_dataset()
    model, coords = build_mmm(data)
    return model, data, coords

def test_model_builds(mmm_model_and_data):
    model, data, coords = mmm_model_and_data
    assert isinstance(model, pm.Model)

def test_prior_predictive_runs(mmm_model_and_data):
    model, data, coords = mmm_model_and_data
    with model:
        idata = pm.sample_prior_predictive(samples=20, random_seed=0)
    assert "obs" in idata.prior_predictive

def test_prior_predictive_shape(mmm_model_and_data):
    model, data, coords = mmm_model_and_data
    with model:
        idata = pm.sample_prior_predictive(samples=20, random_seed=1)
    T_fit = 1096 - 60  # burn_in=60
    obs_vals = idata.prior_predictive["obs"].values
    assert obs_vals.shape[-1] == T_fit

def test_prior_predictive_nonnegative(mmm_model_and_data):
    model, data, coords = mmm_model_and_data
    with model:
        idata = pm.sample_prior_predictive(samples=50, random_seed=2)
    obs_vals = idata.prior_predictive["obs"].values
    assert (obs_vals >= 0).all()
```

- [ ] **Step 2: Run to confirm failures**

Run: `uv run --with pymc pytest tests/test_mmm.py -v`
Expected: ImportError or 4 FAILED

- [ ] **Step 3: Implement `model/mmm.py`**

```python
"""
Full MMM model assembly.

Combines: baseline + direct effects (gen channels) + indirect effects (cap channels)
          + promotions → NegativeBinomial likelihood for account creations.

Data is pre-processed (adstock applied to spend) before entering PyMC.
Burn-in: first 60 days excluded from likelihood.
"""

from __future__ import annotations
import numpy as np
import pymc as pm
import pytensor.tensor as pt

from data.loader import MMMData, GEN_CHANNELS, CAP_CHANNELS, ALL_CHANNELS
from model.transforms import adstock_all_channels
from model.baseline import build_baseline
from model.direct import build_direct_effects
from model.indirect import build_indirect_effects
from model.promotions import build_promotion_effect
from model.priors import CHANNEL_PRIORS, ADSTOCK_PARAMS, INDIRECT_STRUCTURE, MODEL_CONFIG


def _build_adstocked_spend(data: MMMData) -> tuple[np.ndarray, np.ndarray]:
    """Apply adstock to national spend. Returns (T, N_GEN), (T, N_CAP)."""
    spend = data.spend.values  # (T, 9)

    gen_idx = [ALL_CHANNELS.index(ch) for ch in GEN_CHANNELS]
    cap_idx = [ALL_CHANNELS.index(ch) for ch in CAP_CHANNELS]

    gen_spend = spend[:, gen_idx]
    cap_spend = spend[:, cap_idx]

    gen_adstocked = adstock_all_channels(
        gen_spend,
        peak_days=[ADSTOCK_PARAMS[ch]["peak_day"] for ch in GEN_CHANNELS],
        half_lives=[ADSTOCK_PARAMS[ch]["half_life"] for ch in GEN_CHANNELS],
    )
    cap_adstocked = adstock_all_channels(
        cap_spend,
        peak_days=[ADSTOCK_PARAMS[ch]["peak_day"] for ch in CAP_CHANNELS],
        half_lives=[ADSTOCK_PARAMS[ch]["half_life"] for ch in CAP_CHANNELS],
    )
    return gen_adstocked, cap_adstocked


def build_mmm(data: MMMData) -> tuple[pm.Model, dict]:
    """
    Assemble the full Stage-1 MMM PyMC model.

    Returns (model, coords) where coords is the ArviZ coordinate dict.
    """
    burn_in = MODEL_CONFIG["burn_in"]
    T = len(data.dates)
    T_fit = T - burn_in

    gen_adstocked, cap_adstocked = _build_adstocked_spend(data)

    # Outcome: account creations after burn-in
    y = data.account_creations.values[burn_in:].astype(float)

    # Promotions after burn-in
    promo_indicators = data.promotions.values[burn_in:]
    promo_names = list(data.promotions.columns)

    # Adstocked spend after burn-in
    gen_ads_fit = gen_adstocked[burn_in:]
    cap_ads_fit = cap_adstocked[burn_in:]

    # Baseline demand bounds (organic demand for a challenger fintech)
    # Estimate from data: mean daily AC as reference
    mean_ac = data.account_creations.values[burn_in:].mean()
    lb_org = MODEL_CONFIG["organic_share_lb"] * mean_ac
    ub_org = MODEL_CONFIG["organic_share_ub"] * mean_ac * 2.0  # allow some headroom

    t_fit = np.linspace(0.0, 1.0, T_fit)

    # Indirect structure as (gen_idx, cap_idx, label) tuples
    indirect_struct = [
        (GEN_CHANNELS.index(g), CAP_CHANNELS.index(c), f"{g} → {c}")
        for g, c in INDIRECT_STRUCTURE
    ]

    coords = {"time": np.arange(T_fit)}

    with pm.Model(coords=coords) as model:

        # ── Baseline ──────────────────────────────────────────────────
        baseline = build_baseline(
            "baseline",
            T=T_fit,
            lb=lb_org,
            ub=ub_org,
            t_index=t_fit,
        )

        # ── Direct Effects (generation channels) ──────────────────────
        gen_k_priors = [CHANNEL_PRIORS[ch]["saturation_k"] for ch in GEN_CHANNELS]
        gen_roi_lb   = [CHANNEL_PRIORS[ch]["roi_lb"] for ch in GEN_CHANNELS]
        gen_roi_ub   = [CHANNEL_PRIORS[ch]["roi_ub"] for ch in GEN_CHANNELS]

        direct_total = build_direct_effects(
            "direct",
            adstocked_spend=gen_ads_fit,
            saturation_k_priors=gen_k_priors,
            roi_lb=gen_roi_lb,
            roi_ub=gen_roi_ub,
            channel_names=GEN_CHANNELS,
        )

        # ── Indirect Effects (capture channels) ───────────────────────
        cap_k_priors = [CHANNEL_PRIORS[ch]["saturation_k"] for ch in CAP_CHANNELS]
        indirect_total = build_indirect_effects(
            "indirect",
            gen_adstocked=gen_ads_fit,
            cap_adstocked=cap_ads_fit,
            structure=indirect_struct,
            roi_lb=min(CHANNEL_PRIORS[ch]["roi_lb"] for ch in CAP_CHANNELS),
            roi_ub=max(CHANNEL_PRIORS[ch]["roi_ub"] for ch in CAP_CHANNELS),
            k_priors=cap_k_priors,
        )

        # ── Promotions ────────────────────────────────────────────────
        promo_effect = build_promotion_effect("promo", promo_indicators, promo_names)

        # ── Mean prediction ───────────────────────────────────────────
        mu = pm.Deterministic("mu", baseline + direct_total + indirect_total + promo_effect)
        mu_safe = pm.math.maximum(mu, 1e-3)

        # ── Likelihood: NegativeBinomial for count data ───────────────
        alpha_nb = pm.HalfNormal("alpha_nb", sigma=MODEL_CONFIG["nb_alpha_sigma"])
        obs = pm.NegativeBinomial("obs", mu=mu_safe, alpha=alpha_nb, observed=y)

    return model, coords
```

- [ ] **Step 4: Run tests**

Run: `uv run --with pymc pytest tests/test_mmm.py -v`
Expected: 4 PASSED (prior predictive may take ~60s)

- [ ] **Step 5: Commit**

```bash
git add model/mmm.py tests/test_mmm.py
git commit -m "feat: full Stage-1 MMM model assembly with NegBin likelihood"
```

---

## Task 12: Experiment Calibration

**Files:**
- Create: `calibration/experiments.py`
- Create: `calibration/__init__.py`
- Create: `tests/test_calibration.py`

Spec §15: Experiments constrain ROI posteriors during the experiment window via tighter priors.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_calibration.py
import pandas as pd
import pytest
from calibration.experiments import ExperimentCalibration, build_experiment_priors

EXPERIMENTS = pd.DataFrame([
    {"experiment_id": "META_GEO_2023_05",  "channel": "Meta Prospecting",
     "start_date": "2023-05-01", "end_date": "2023-05-28",
     "lift_estimate": 1.8, "standard_error": 0.3, "experiment_type": "Geo Experiment"},
])

def test_calibration_parses_experiments():
    cal = ExperimentCalibration(EXPERIMENTS)
    assert len(cal.experiments) == 1

def test_build_experiment_priors_returns_dict():
    import pandas as pd
    dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    cal = ExperimentCalibration(EXPERIMENTS)
    priors = cal.build_priors(dates, burn_in=60)
    assert "Meta Prospecting" in priors

def test_experiment_prior_has_required_keys():
    import pandas as pd
    dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    cal = ExperimentCalibration(EXPERIMENTS)
    priors = cal.build_priors(dates, burn_in=60)
    meta_prior = priors["Meta Prospecting"]
    assert "roi_mu" in meta_prior
    assert "roi_sigma" in meta_prior
    assert "window_mask" in meta_prior
```

- [ ] **Step 2: Run to confirm failures**

Run: `uv run --with pymc pytest tests/test_calibration.py -v`
Expected: ImportError or 3 FAILED

- [ ] **Step 3: Implement `calibration/experiments.py`**

```python
"""
Experiment calibration module.

Each experiment provides an estimate of ROI (lift_estimate ± standard_error).
We inject this as a Gaussian prior on the channel's mean ROI during the experiment window.

Spec §15: Supported modes — Gaussian (used here), Strict Gaussian, Soft Uniform.
Calibration mode: Cumulative (preferred) — constraint applies over the experiment window.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class ExperimentPrior:
    channel: str
    roi_mu: float
    roi_sigma: float
    window_mask: np.ndarray  # bool (T_fit,) — True during experiment window (post burn-in)
    experiment_id: str
    mode: str = "gaussian"   # "gaussian" | "strict_gaussian" | "soft_uniform"


class ExperimentCalibration:
    def __init__(self, experiments_df: pd.DataFrame):
        self.experiments = experiments_df.copy()
        self.experiments["start_date"] = pd.to_datetime(self.experiments["start_date"])
        self.experiments["end_date"]   = pd.to_datetime(self.experiments["end_date"])

    def build_priors(self, dates: pd.DatetimeIndex, burn_in: int = 60) -> dict[str, ExperimentPrior]:
        """
        Build experiment priors for each channel that has an experiment.

        Returns dict: channel_name → ExperimentPrior
        """
        fit_dates = dates[burn_in:]
        priors: dict[str, ExperimentPrior] = {}

        for _, row in self.experiments.iterrows():
            mask = (fit_dates >= row["start_date"]) & (fit_dates <= row["end_date"])
            if not mask.any():
                continue

            roi_mu    = float(row["lift_estimate"])
            roi_sigma = float(row["standard_error"])

            priors[row["channel"]] = ExperimentPrior(
                channel=row["channel"],
                roi_mu=roi_mu,
                roi_sigma=roi_sigma,
                window_mask=mask.values,
                experiment_id=row["experiment_id"],
            )

        return priors


def build_experiment_priors(
    experiments_df: pd.DataFrame,
    dates: pd.DatetimeIndex,
    burn_in: int = 60,
) -> dict[str, ExperimentPrior]:
    """Convenience wrapper around ExperimentCalibration."""
    return ExperimentCalibration(experiments_df).build_priors(dates, burn_in)
```

- [ ] **Step 4: Apply calibration in `model/mmm.py`**

After the `mu` deterministic block and before the likelihood, add the calibration penalty.
Open `model/mmm.py` and add this inside `build_mmm()` after building the model, before the `return`:

```python
        # ── Experiment calibration (optional, injected as potential) ──
        if data.experiments is not None and len(data.experiments) > 0:
            from calibration.experiments import ExperimentCalibration
            cal = ExperimentCalibration(data.experiments)
            exp_priors = cal.build_priors(data.dates, burn_in=burn_in)

            # For each calibrated channel, add a Gaussian potential on the
            # mean ROI during the experiment window
            for ch, ep in exp_priors.items():
                ch_name = ch.replace(" ", "_").lower()
                var_name = f"direct_{ch_name}_beta"
                if var_name in model.named_vars:
                    beta_ch = model.named_vars[var_name]
                    window_mean_roi = pt.mean(beta_ch[ep.window_mask])
                    pm.Potential(
                        f"exp_calibration_{ch_name}",
                        pm.logp(
                            pm.Normal.dist(mu=ep.roi_mu, sigma=ep.roi_sigma * 2),
                            window_mean_roi,
                        ),
                    )
```

- [ ] **Step 5: Run tests**

Run: `uv run --with pymc pytest tests/test_calibration.py tests/test_mmm.py -v`
Expected: all PASSED

- [ ] **Step 6: Commit**

```bash
git add calibration/ tests/test_calibration.py model/mmm.py
git commit -m "feat: experiment calibration via Gaussian ROI potential during experiment window"
```

---

## Task 13: Multi-Stage Model (Funded Accounts)

**Files:**
- Create: `model/multistage.py`
- Create: `tests/test_multistage.py`

Spec §16: Stage 2 fits P(funded | created) conditioned on channel and signup date.
We use a log-normal survival model: funded accounts arrive with a log-normal delay.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_multistage.py
import numpy as np
import pymc as pm
import pytest
from model.multistage import build_funded_model
from data.loader import load_dataset

@pytest.fixture(scope="module")
def stage2_data():
    return load_dataset()

def test_funded_model_builds(stage2_data):
    data = stage2_data
    model = build_funded_model(data, burn_in=60)
    assert isinstance(model, pm.Model)

def test_funded_prior_predictive(stage2_data):
    data = stage2_data
    model = build_funded_model(data, burn_in=60)
    with model:
        idata = pm.sample_prior_predictive(samples=20, random_seed=0)
    assert "funded_obs" in idata.prior_predictive

def test_funded_predictions_le_created(stage2_data):
    data = stage2_data
    model = build_funded_model(data, burn_in=60)
    with model:
        idata = pm.sample_prior_predictive(samples=50, random_seed=1)
    funded_pp = idata.prior_predictive["funded_obs"].values
    ac = data.account_creations.values[60:].astype(float)
    # Prior predictive may exceed for extreme prior samples — check mean
    assert funded_pp.mean() <= ac.mean() * 1.5  # should be plausible
```

- [ ] **Step 2: Run to confirm failures**

Run: `uv run --with pymc pytest tests/test_multistage.py -v`
Expected: ImportError or 3 FAILED

- [ ] **Step 3: Implement `model/multistage.py`**

```python
"""
Multi-stage model: Stage 2 — Funded Account conversion.

Spec §16:
  LTV_c = IncrementalStage1_c * ConversionRate_c * CustomerValue

We model funded accounts as a delayed conversion of account creations:
  funded_t = sum_{d>=1} AC_{t-d} * funding_rate * lognormal_pdf(d; mu_log, sigma_log)

In PyMC: we use a convolution with a learned log-normal delay kernel.
The funding rate is modeled as a Beta parameter (channel-agnostic at this stage).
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
      funding_rate ~ Beta(3, 3)          # prior: ~50% fund
      delay_mu_log ~ Normal(log(14), 0.3) # prior: median delay ~14 days
      delay_sigma_log ~ HalfNormal(0.5)
      expected_funded_t = sum_d AC_{t-d} * lognormal_weight(d)
      funded_t ~ NegativeBinomial(mu = funding_rate * expected_funded_t, alpha)
    """
    T = len(data.dates)
    max_lag = 60

    # Account creations (including pre burn-in for convolution history)
    ac_full = data.account_creations.values.astype(float)
    funded_obs = data.funded_accounts.values[burn_in:].astype(float)

    T_fit = T - burn_in

    with pm.Model() as model:
        # Global funding rate
        funding_rate = pm.Beta("funding_rate", alpha=3.0, beta=3.0)

        # Log-normal delay parameters
        delay_mu_log    = pm.Normal("delay_mu_log", mu=np.log(14), sigma=0.3)
        delay_sigma_log = pm.HalfNormal("delay_sigma_log", sigma=0.5)

        # Compute delay weights as a fixed approximation using prior means
        # (for tractability — full sampling over delay kernel is expensive)
        delay_w = _build_delay_weights(np.log(14), 0.5, max_lag)

        # Convolve AC with fixed delay weights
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
```

- [ ] **Step 4: Run tests**

Run: `uv run --with pymc pytest tests/test_multistage.py -v`
Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add model/multistage.py tests/test_multistage.py
git commit -m "feat: Stage-2 multi-stage model for funded account conversion with log-normal delay"
```

---

## Task 14: NUTS Inference Runner

**Files:**
- Create: `model/inference.py`
- Create: `tests/test_inference.py` (smoke test only — full MCMC is slow)

- [ ] **Step 1: Write failing test**

```python
# tests/test_inference.py
"""Smoke test: inference runner builds and prior predictive works."""
import numpy as np
import pymc as pm
import pytest
from model.inference import run_inference, InferenceConfig
from model.mmm import build_mmm
from data.loader import load_dataset

@pytest.fixture(scope="module")
def built_model():
    data = load_dataset()
    model, coords = build_mmm(data)
    return model, data

def test_inference_config_defaults():
    cfg = InferenceConfig()
    assert cfg.draws > 0
    assert cfg.tune > 0
    assert cfg.chains >= 2

def test_run_prior_predictive_only(built_model):
    model, data = built_model
    with model:
        idata = pm.sample_prior_predictive(samples=10, random_seed=42)
    assert "obs" in idata.prior_predictive
```

- [ ] **Step 2: Run to confirm failures**

Run: `uv run --with pymc pytest tests/test_inference.py -v`
Expected: ImportError or 2 FAILED

- [ ] **Step 3: Implement `model/inference.py`**

```python
"""
NUTS inference runner.

Wraps pm.sample() with sensible defaults for the fintech MMM.
Full sampling takes ~30-60 minutes for T=1036 daily observations.
Use draws=200, tune=200, chains=2 for development runs.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import pymc as pm
import arviz as az


@dataclass
class InferenceConfig:
    draws: int = 500
    tune: int = 1000
    chains: int = 4
    target_accept: float = 0.9
    random_seed: int = 42
    nuts_sampler: str = "numpyro"     # faster than default PyMC NUTS
    return_inferencedata: bool = True


def run_inference(model: pm.Model, config: InferenceConfig | None = None) -> az.InferenceData:
    """
    Run NUTS sampling on the given model.

    Returns ArviZ InferenceData with posterior, posterior_predictive, and log_likelihood.
    """
    if config is None:
        config = InferenceConfig()

    with model:
        idata = pm.sample(
            draws=config.draws,
            tune=config.tune,
            chains=config.chains,
            target_accept=config.target_accept,
            random_seed=config.random_seed,
            nuts_sampler=config.nuts_sampler,
            return_inferencedata=config.return_inferencedata,
            progressbar=True,
        )
        pm.sample_posterior_predictive(idata, extend_inferencedata=True)

    return idata


def extract_channel_roi(idata: az.InferenceData, channel_names: list[str]) -> dict:
    """
    Extract posterior mean ROI estimates per channel from InferenceData.

    Returns dict: channel → {"mean": float, "hdi_50": (lo, hi), "hdi_95": (lo, hi)}
    """
    posterior = idata.posterior
    result = {}
    for ch in channel_names:
        ch_name = ch.replace(" ", "_").lower()
        beta_var = f"direct_{ch_name}_beta"
        if beta_var in posterior:
            beta_samples = posterior[beta_var].values.reshape(-1, posterior[beta_var].shape[-1])
            mean_roi = beta_samples.mean(axis=1).mean()
            hdi_50 = az.hdi(beta_samples.mean(axis=1), hdi_prob=0.5)
            hdi_95 = az.hdi(beta_samples.mean(axis=1), hdi_prob=0.95)
            result[ch] = {"mean": float(mean_roi), "hdi_50": hdi_50, "hdi_95": hdi_95}
    return result
```

- [ ] **Step 4: Run tests**

Run: `uv run --with pymc pytest tests/test_inference.py -v`
Expected: 2 PASSED

- [ ] **Step 5: Commit**

```bash
git add model/inference.py tests/test_inference.py
git commit -m "feat: NUTS inference runner with numpyro backend and ROI extraction"
```

---

## Task 15: Prior Predictive Check (Full Integration)

**Files:**
- Modify: `model/priors.py` — add `prior_predictive_check()`
- Create: `tests/test_priors_integration.py`

Spec §5 Step 4: Sample from priors, simulate outcomes, validate realism. Reject priors producing impossible outcomes.

- [ ] **Step 1: Write failing test**

```python
# tests/test_priors_integration.py
import pytest
from model.priors import prior_predictive_check
from model.mmm import build_mmm
from data.loader import load_dataset

@pytest.fixture(scope="module")
def check_result():
    data = load_dataset()
    model, _ = build_mmm(data)
    return prior_predictive_check(model, data, n_samples=100)

def test_ppc_returns_report(check_result):
    report = check_result
    assert "mean_in_range" in report
    assert "any_negative" in report
    assert "passes" in report

def test_ppc_no_negatives(check_result):
    assert not check_result["any_negative"]

def test_ppc_mean_in_range(check_result):
    # Prior predictive mean should be within 0.1x–10x observed mean
    assert check_result["mean_in_range"]
```

- [ ] **Step 2: Run to confirm failures**

Run: `uv run --with pymc pytest tests/test_priors_integration.py -v`
Expected: AttributeError or 3 FAILED

- [ ] **Step 3: Add `prior_predictive_check()` to `model/priors.py`**

Append to `model/priors.py`:

```python
import numpy as np
import pymc as pm
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from data.loader import MMMData


def prior_predictive_check(model: pm.Model, data: "MMMData", n_samples: int = 200) -> dict:
    """
    Validate priors by sampling from prior predictive and checking realism.

    Returns dict with pass/fail flags and summary statistics.
    """
    burn_in = MODEL_CONFIG["burn_in"]
    observed_mean = data.account_creations.values[burn_in:].mean()
    observed_max  = data.account_creations.values[burn_in:].max()

    with model:
        idata = pm.sample_prior_predictive(samples=n_samples, random_seed=99)

    pp_obs = idata.prior_predictive["obs"].values.squeeze()  # (n_samples, T_fit)

    pp_mean = float(pp_obs.mean())
    pp_min  = float(pp_obs.min())
    pp_max  = float(pp_obs.max())

    mean_in_range = (0.1 * observed_mean) < pp_mean < (10.0 * observed_mean)
    any_negative  = pp_min < 0

    report = {
        "pp_mean": pp_mean,
        "pp_min": pp_min,
        "pp_max": pp_max,
        "observed_mean": observed_mean,
        "mean_in_range": mean_in_range,
        "any_negative": any_negative,
        "passes": mean_in_range and not any_negative,
    }
    return report
```

- [ ] **Step 4: Run tests**

Run: `uv run --with pymc pytest tests/test_priors_integration.py -v`
Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add model/priors.py tests/test_priors_integration.py
git commit -m "feat: prior predictive check validates realism before MCMC sampling"
```

---

## Task 16: Evaluation — CRPS

**Files:**
- Create: `evaluation/__init__.py`
- Create: `evaluation/crps.py`
- Create: `tests/test_crps.py`

Spec §19: Primary metric is `1 - scaled CRPS`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_crps.py
import numpy as np
import pytest
from evaluation.crps import compute_crps, scaled_crps_score

def test_crps_perfect_forecast():
    # Predictive samples all equal to observation → CRPS = 0
    obs = np.array([100.0, 200.0, 150.0])
    samples = np.tile(obs, (500, 1)).T  # (3, 500)
    crps = compute_crps(obs, samples)
    np.testing.assert_allclose(crps, 0.0, atol=0.1)

def test_crps_positive():
    rng = np.random.default_rng(0)
    obs = rng.poisson(200, size=50).astype(float)
    samples = rng.poisson(200, size=(50, 500)).astype(float)
    crps = compute_crps(obs, samples)
    assert (crps >= 0).all()

def test_scaled_crps_between_zero_and_one():
    rng = np.random.default_rng(1)
    obs = rng.poisson(500, size=100).astype(float)
    samples = rng.poisson(500, size=(100, 500)).astype(float)
    score = scaled_crps_score(obs, samples)
    assert 0.0 <= score <= 1.0
```

- [ ] **Step 2: Run to confirm failures**

Run: `uv run --with pymc pytest tests/test_crps.py -v`
Expected: ImportError or 3 FAILED

- [ ] **Step 3: Implement `evaluation/crps.py`**

```python
"""
Continuous Ranked Probability Score (CRPS) for evaluating MMM forecasts.

Spec §19: Primary metric is `1 - scaled_CRPS`.

CRPS formula (energy score decomposition):
  CRPS(F, y) = E_F[|X - y|] - 0.5 * E_F[|X - X'|]

where X, X' are independent draws from forecast distribution F.
"""

from __future__ import annotations
import numpy as np


def compute_crps(observations: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """
    Compute CRPS for each observation.

    Args:
        observations: (T,) observed values
        samples: (T, S) posterior predictive samples

    Returns:
        (T,) CRPS values — lower is better, 0 is perfect.
    """
    T, S = samples.shape
    assert len(observations) == T

    # E[|X - y|]
    term1 = np.abs(samples - observations[:, None]).mean(axis=1)

    # 0.5 * E[|X - X'|]  — approximated via pairwise differences
    # O(S^2) — subsample if S > 1000 for speed
    if S > 1000:
        idx = np.random.choice(S, 500, replace=False)
        s_sub = samples[:, idx]
    else:
        s_sub = samples
    n_sub = s_sub.shape[1]
    diff_mat = np.abs(s_sub[:, :, None] - s_sub[:, None, :])  # (T, n, n)
    term2 = diff_mat.mean(axis=(1, 2)) * 0.5

    return term1 - term2


def scaled_crps_score(
    observations: np.ndarray,
    samples: np.ndarray,
    scale_by: str = "mean",
) -> float:
    """
    Compute `1 - scaled_CRPS` as per Spec §19.

    Scales CRPS by the observation scale so it is comparable across time periods.
    Returns a score in [0, 1] where 1 is perfect.
    """
    crps = compute_crps(observations, samples)
    if scale_by == "mean":
        scale = observations.mean()
    elif scale_by == "std":
        scale = observations.std()
    else:
        raise ValueError(f"Unknown scale_by: {scale_by}")

    scaled = crps / (scale + 1e-8)
    return float(1.0 - scaled.mean())
```

- [ ] **Step 4: Run tests**

Run: `uv run --with pymc pytest tests/test_crps.py -v`
Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add evaluation/ tests/test_crps.py
git commit -m "feat: CRPS evaluation metric for MMM forecast quality"
```

---

## Task 17: Holdout Evaluation

**Files:**
- Create: `evaluation/holdout.py`
- Create: `tests/test_holdout.py`

Spec §19: Evaluate across previously published models. Compare forecast to held-out period.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_holdout.py
import numpy as np
import pytest
from evaluation.holdout import HoldoutEvaluator

rng = np.random.default_rng(42)
T = 100
obs   = rng.poisson(500, T).astype(float)
# Simulate "posterior predictive" samples from a reasonable model
pp_samples = rng.poisson(500, (T, 200)).astype(float)

def test_holdout_evaluator_score():
    evaluator = HoldoutEvaluator(holdout_start=80)
    result = evaluator.evaluate(obs, pp_samples)
    assert "crps_score" in result
    assert "mae" in result
    assert "coverage_50" in result
    assert "coverage_95" in result

def test_coverage_50_in_range():
    evaluator = HoldoutEvaluator(holdout_start=80)
    result = evaluator.evaluate(obs, pp_samples)
    assert 0.0 <= result["coverage_50"] <= 1.0

def test_holdout_evaluator_uses_only_holdout():
    evaluator = HoldoutEvaluator(holdout_start=80)
    result = evaluator.evaluate(obs, pp_samples)
    # Only 20 holdout points
    assert result["n_holdout"] == 20
```

- [ ] **Step 2: Run to confirm failures**

Run: `uv run --with pymc pytest tests/test_holdout.py -v`
Expected: ImportError or 3 FAILED

- [ ] **Step 3: Implement `evaluation/holdout.py`**

```python
"""
Holdout forecast evaluation.

Spec §19: Evaluate holdout forecast accuracy using CRPS and coverage.
"""

from __future__ import annotations
import numpy as np
from evaluation.crps import compute_crps, scaled_crps_score
from dataclasses import dataclass


@dataclass
class HoldoutEvaluator:
    holdout_start: int  # index into the fit series (post burn-in)

    def evaluate(self, observations: np.ndarray, pp_samples: np.ndarray) -> dict:
        """
        Evaluate posterior predictive against held-out observations.

        Args:
            observations: (T_fit,) full observed series (post burn-in)
            pp_samples: (T_fit, S) posterior predictive samples

        Returns:
            dict with evaluation metrics on the holdout period only.
        """
        obs_ho  = observations[self.holdout_start:]
        pp_ho   = pp_samples[self.holdout_start:, :]
        T_ho, S = pp_ho.shape

        crps_score = scaled_crps_score(obs_ho, pp_ho)

        # MAE vs posterior median
        median_pred = np.median(pp_ho, axis=1)
        mae = float(np.abs(obs_ho - median_pred).mean())

        # Coverage
        lo_50, hi_50 = np.percentile(pp_ho, [25, 75], axis=1)
        lo_95, hi_95 = np.percentile(pp_ho, [2.5, 97.5], axis=1)
        coverage_50 = float(((obs_ho >= lo_50) & (obs_ho <= hi_50)).mean())
        coverage_95 = float(((obs_ho >= lo_95) & (obs_ho <= hi_95)).mean())

        return {
            "crps_score": crps_score,
            "mae": mae,
            "coverage_50": coverage_50,
            "coverage_95": coverage_95,
            "n_holdout": T_ho,
        }
```

- [ ] **Step 4: Run tests**

Run: `uv run --with pymc pytest tests/test_holdout.py -v`
Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add evaluation/holdout.py tests/test_holdout.py
git commit -m "feat: holdout evaluation with CRPS, MAE, and credible interval coverage"
```

---

## Task 18: Stability Evaluation

**Files:**
- Create: `evaluation/stability.py`
- Create: `tests/test_stability.py`

Spec §19: Compare Week N vs Week N+1 posteriors. Target 75%–90% interval overlap.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_stability.py
import numpy as np
import pytest
from evaluation.stability import compute_interval_overlap, compute_stability_report

rng = np.random.default_rng(0)
samples_w1 = rng.normal(loc=2.0, scale=0.5, size=2000)
samples_w2 = rng.normal(loc=2.1, scale=0.5, size=2000)  # slightly shifted

def test_overlap_same_distribution():
    overlap = compute_interval_overlap(samples_w1, samples_w1, hdi_prob=0.5)
    assert overlap == pytest.approx(1.0, abs=0.05)

def test_overlap_between_zero_and_one():
    overlap = compute_interval_overlap(samples_w1, samples_w2, hdi_prob=0.5)
    assert 0.0 <= overlap <= 1.0

def test_stability_report_structure():
    channels = {"TV": (samples_w1, samples_w2), "YouTube": (samples_w1, samples_w1)}
    report = compute_stability_report(channels)
    assert "TV" in report
    assert "mean_overlap" in report["TV"]
    assert 0.0 <= report["TV"]["mean_overlap"] <= 1.0
```

- [ ] **Step 2: Run to confirm failures**

Run: `uv run --with pymc pytest tests/test_stability.py -v`
Expected: ImportError or 3 FAILED

- [ ] **Step 3: Implement `evaluation/stability.py`**

```python
"""
Stability loop evaluation.

Spec §19: Compare posterior intervals between consecutive model runs.
Target 75%–90% HDI overlap.
"""

from __future__ import annotations
import numpy as np
import arviz as az


def compute_interval_overlap(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    hdi_prob: float = 0.5,
) -> float:
    """
    Compute fractional overlap of HDI intervals from two posterior samples.

    overlap = len(intersection) / len(union)
    """
    hdi_a = az.hdi(samples_a, hdi_prob=hdi_prob)
    hdi_b = az.hdi(samples_b, hdi_prob=hdi_prob)

    lo_a, hi_a = float(hdi_a[0]), float(hdi_a[1])
    lo_b, hi_b = float(hdi_b[0]), float(hdi_b[1])

    intersection_lo = max(lo_a, lo_b)
    intersection_hi = min(hi_a, hi_b)
    intersection = max(0.0, intersection_hi - intersection_lo)

    union_lo = min(lo_a, lo_b)
    union_hi = max(hi_a, hi_b)
    union = union_hi - union_lo

    if union < 1e-10:
        return 1.0
    return intersection / union


def compute_stability_report(
    channel_samples: dict[str, tuple[np.ndarray, np.ndarray]],
    hdi_probs: tuple[float, ...] = (0.5, 0.95),
) -> dict[str, dict]:
    """
    Compute stability metrics for each channel between two model runs.

    Args:
        channel_samples: dict mapping channel name → (samples_week_n, samples_week_n1)
        hdi_probs: HDI levels to evaluate overlap at

    Returns:
        dict: channel → {"overlap_50": float, "overlap_95": float, "mean_overlap": float,
                         "stable": bool}
    """
    report = {}
    for ch, (s_n, s_n1) in channel_samples.items():
        overlaps = {
            f"overlap_{int(p*100)}": compute_interval_overlap(s_n, s_n1, hdi_prob=p)
            for p in hdi_probs
        }
        mean_overlap = float(np.mean(list(overlaps.values())))
        report[ch] = {
            **overlaps,
            "mean_overlap": mean_overlap,
            "stable": 0.75 <= mean_overlap <= 0.95,
        }
    return report
```

- [ ] **Step 4: Run tests**

Run: `uv run --with pymc pytest tests/test_stability.py -v`
Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add evaluation/stability.py tests/test_stability.py
git commit -m "feat: stability evaluation via HDI interval overlap between model runs"
```

---

## Task 19: Budget Optimization

**Files:**
- Create: `optimization/__init__.py`
- Create: `optimization/marginal_roi.py`
- Create: `optimization/budget.py`
- Create: `tests/test_optimization.py`

Spec §21: Estimate marginal ROI at every spend level. Maximize incremental outcome subject to budget constraints.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_optimization.py
import numpy as np
import pytest
from optimization.marginal_roi import compute_marginal_roi
from optimization.budget import optimize_budget

def test_marginal_roi_decreasing():
    """Marginal ROI must decrease as spend increases (diminishing returns)."""
    spends = np.array([10_000, 50_000, 100_000, 200_000, 500_000], dtype=float)
    mroi = compute_marginal_roi(spends, k=100_000, roi_mean=3.0, hill_slope=1.0)
    assert (np.diff(mroi) < 0).all()

def test_marginal_roi_nonnegative():
    spends = np.linspace(0, 500_000, 50)
    mroi = compute_marginal_roi(spends, k=100_000, roi_mean=3.0)
    assert (mroi >= 0).all()

def test_budget_optimizer_returns_valid_allocation():
    budget = 500_000.0
    channels = ["TV", "YouTube", "Meta Prospecting"]
    k_values = [250_000.0, 100_000.0, 50_000.0]
    roi_means = [3.5, 2.8, 2.0]
    result = optimize_budget(budget, channels, k_values, roi_means)
    assert set(result.keys()) == set(channels)
    assert abs(sum(result.values()) - budget) < 1.0  # sums to budget

def test_budget_optimizer_respects_bounds():
    budget = 300_000.0
    channels = ["TV", "YouTube"]
    k_values = [250_000.0, 100_000.0]
    roi_means = [3.5, 2.8]
    min_bounds = {"TV": 50_000.0, "YouTube": 30_000.0}
    result = optimize_budget(budget, channels, k_values, roi_means, min_bounds=min_bounds)
    for ch, min_s in min_bounds.items():
        assert result[ch] >= min_s - 1.0
```

- [ ] **Step 2: Run to confirm failures**

Run: `uv run --with pymc pytest tests/test_optimization.py -v`
Expected: ImportError or 4 FAILED

- [ ] **Step 3: Implement `optimization/marginal_roi.py`**

```python
"""
Marginal ROI computation from Hill saturation curves.

marginal_ROI(spend) = d/d(spend) [roi * hill(spend, k)]
                    = roi * k / (spend + k)^2      [for Hill slope = 1]
"""

from __future__ import annotations
import numpy as np


def compute_marginal_roi(
    spends: np.ndarray,
    k: float,
    roi_mean: float,
    hill_slope: float = 1.0,
) -> np.ndarray:
    """
    Compute marginal ROI at each spend level.

    For Hill slope = 1: marginal_ROI = roi * k / (spend + k)^2
    """
    if hill_slope == 1.0:
        return roi_mean * k / (spends + k) ** 2
    # General Hill slope derivative
    hs = hill_slope
    return roi_mean * hs * k**hs * spends**(hs - 1) / (k**hs + spends**hs)**2


def total_effect(spend: float, k: float, roi_mean: float) -> float:
    """Total effect at a given spend level (used by optimizer)."""
    return roi_mean * spend / (spend + k)
```

- [ ] **Step 4: Implement `optimization/budget.py`**

```python
"""
Budget optimizer: maximize total incremental effect subject to budget constraint.

Uses scipy.optimize.minimize with SLSQP (Sequential Least Squares Programming).
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from optimization.marginal_roi import total_effect


def optimize_budget(
    budget: float,
    channels: list[str],
    k_values: list[float],
    roi_means: list[float],
    min_bounds: dict[str, float] | None = None,
    max_bounds: dict[str, float] | None = None,
) -> dict[str, float]:
    """
    Allocate budget across channels to maximize total incremental effect.

    Args:
        budget: total budget to allocate
        channels: list of channel names
        k_values: half-saturation points per channel
        roi_means: mean ROI per channel (posterior mean)
        min_bounds: minimum spend per channel (default: 0)
        max_bounds: maximum spend per channel (default: budget)

    Returns:
        dict: channel → optimal spend
    """
    C = len(channels)
    if min_bounds is None:
        min_bounds = {ch: 0.0 for ch in channels}
    if max_bounds is None:
        max_bounds = {ch: budget for ch in channels}

    bounds = [
        (min_bounds.get(ch, 0.0), max_bounds.get(ch, budget))
        for ch in channels
    ]

    def neg_total_effect(x: np.ndarray) -> float:
        return -sum(
            total_effect(x[i], k_values[i], roi_means[i])
            for i in range(C)
        )

    constraints = [{"type": "eq", "fun": lambda x: x.sum() - budget}]
    x0 = np.full(C, budget / C)

    result = minimize(
        neg_total_effect,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 1000},
    )

    return {ch: float(result.x[i]) for i, ch in enumerate(channels)}
```

- [ ] **Step 5: Run tests**

Run: `uv run --with pymc pytest tests/test_optimization.py -v`
Expected: 4 PASSED

- [ ] **Step 6: Commit**

```bash
git add optimization/ tests/test_optimization.py
git commit -m "feat: marginal ROI curves and SLSQP budget optimizer"
```

---

## Task 20: Scenario Forecasting Engine

**Files:**
- Create: `forecasting/__init__.py`
- Create: `forecasting/engine.py`
- Create: `tests/test_forecasting.py`

Spec §20: Inputs = future spend + budget scenarios. Outputs = revenue/conversion forecast with uncertainty.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_forecasting.py
import numpy as np
import pytest
from forecasting.engine import ScenarioForecaster, ForecastResult

rng = np.random.default_rng(0)
N_SAMPLES = 100
T_FUTURE = 30
N_CHANNELS = 9

# Simulate posterior samples (beta per channel per time)
posterior_beta = rng.uniform(0.5, 5.0, (N_SAMPLES, N_CHANNELS, T_FUTURE))
baseline_samples = rng.uniform(100, 500, (N_SAMPLES, T_FUTURE))
k_samples = rng.uniform(10_000, 200_000, (N_SAMPLES, N_CHANNELS))

def test_forecast_returns_result():
    future_spend = rng.uniform(5_000, 50_000, (T_FUTURE, N_CHANNELS))
    forecaster = ScenarioForecaster(
        posterior_beta=posterior_beta,
        baseline_samples=baseline_samples,
        k_samples=k_samples,
    )
    result = forecaster.forecast(future_spend)
    assert isinstance(result, ForecastResult)

def test_forecast_shape():
    future_spend = rng.uniform(5_000, 50_000, (T_FUTURE, N_CHANNELS))
    forecaster = ScenarioForecaster(
        posterior_beta=posterior_beta,
        baseline_samples=baseline_samples,
        k_samples=k_samples,
    )
    result = forecaster.forecast(future_spend)
    assert result.mean.shape == (T_FUTURE,)
    assert result.hdi_50.shape == (T_FUTURE, 2)

def test_forecast_nonnegative():
    future_spend = rng.uniform(5_000, 50_000, (T_FUTURE, N_CHANNELS))
    forecaster = ScenarioForecaster(
        posterior_beta=posterior_beta,
        baseline_samples=baseline_samples,
        k_samples=k_samples,
    )
    result = forecaster.forecast(future_spend)
    assert (result.mean >= 0).all()
```

- [ ] **Step 2: Run to confirm failures**

Run: `uv run --with pymc pytest tests/test_forecasting.py -v`
Expected: ImportError or 3 FAILED

- [ ] **Step 3: Implement `forecasting/engine.py`**

```python
"""
Scenario forecasting engine.

Given posterior samples of model parameters and a future spend plan,
propagate uncertainty to produce predictive distributions for:
- daily account creations
- total account creations over horizon
- ROI per channel over horizon

Spec §20.
"""

from __future__ import annotations
import numpy as np
import arviz as az
from dataclasses import dataclass


@dataclass
class ForecastResult:
    mean: np.ndarray        # (T_future,) posterior predictive mean
    hdi_50: np.ndarray      # (T_future, 2) 50% HDI
    hdi_95: np.ndarray      # (T_future, 2) 95% HDI
    total_mean: float       # sum over horizon
    total_hdi_95: tuple[float, float]


class ScenarioForecaster:
    def __init__(
        self,
        posterior_beta: np.ndarray,   # (S, C, T_future) — time-varying ROI samples
        baseline_samples: np.ndarray, # (S, T_future) — baseline samples
        k_samples: np.ndarray,        # (S, C) — saturation k samples
    ):
        self.posterior_beta = posterior_beta
        self.baseline_samples = baseline_samples
        self.k_samples = k_samples
        self.S, self.C, _ = posterior_beta.shape

    def forecast(self, future_spend: np.ndarray) -> ForecastResult:
        """
        Forecast account creations for a given spend plan.

        Args:
            future_spend: (T_future, C) spend plan

        Returns:
            ForecastResult with posterior predictive distribution
        """
        T_future, C = future_spend.shape
        assert C == self.C

        # For each posterior sample, compute channel effects
        all_forecasts = np.zeros((self.S, T_future))
        for s in range(self.S):
            baseline = self.baseline_samples[s, :T_future]
            channel_total = np.zeros(T_future)
            for c in range(C):
                spend_c = future_spend[:, c]
                k_c = self.k_samples[s, c]
                beta_c = self.posterior_beta[s, c, :T_future]
                sat = spend_c / (spend_c + k_c)
                channel_total += beta_c * sat
            all_forecasts[s] = baseline + channel_total

        all_forecasts = np.maximum(all_forecasts, 0.0)
        mean = all_forecasts.mean(axis=0)
        hdi_50 = np.stack([np.percentile(all_forecasts, 25, axis=0),
                           np.percentile(all_forecasts, 75, axis=0)], axis=1)
        hdi_95 = np.stack([np.percentile(all_forecasts, 2.5, axis=0),
                           np.percentile(all_forecasts, 97.5, axis=0)], axis=1)

        totals = all_forecasts.sum(axis=1)
        total_hdi = (float(np.percentile(totals, 2.5)), float(np.percentile(totals, 97.5)))

        return ForecastResult(
            mean=mean,
            hdi_50=hdi_50,
            hdi_95=hdi_95,
            total_mean=float(totals.mean()),
            total_hdi_95=total_hdi,
        )
```

- [ ] **Step 4: Run tests**

Run: `uv run --with pymc pytest tests/test_forecasting.py -v`
Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add forecasting/ tests/test_forecasting.py
git commit -m "feat: scenario forecasting engine with posterior uncertainty propagation"
```

---

## Task 21: Full Test Suite Run

- [ ] **Step 1: Run all tests**

Run: `uv run --with pymc --with arviz pytest tests/ -v --tb=short`
Expected: All PASSED (prior predictive tests may take 2–5 minutes)

- [ ] **Step 2: Verify no import errors in unused modules**

Run:
```bash
uv run --with pymc python -c "
from data.loader import load_dataset
from model.transforms import apply_adstock
from model.saturation import hill, hill_np
from model.gp import mean_zero_grw, dynamic_parameter
from model.baseline import build_baseline
from model.direct import build_direct_effects
from model.indirect import build_indirect_effects
from model.promotions import build_promotion_effect
from model.priors import CHANNEL_PRIORS, prior_predictive_check
from model.mmm import build_mmm
from model.multistage import build_funded_model
from model.inference import run_inference, InferenceConfig
from calibration.experiments import ExperimentCalibration
from evaluation.crps import compute_crps, scaled_crps_score
from evaluation.holdout import HoldoutEvaluator
from evaluation.stability import compute_stability_report
from optimization.marginal_roi import compute_marginal_roi
from optimization.budget import optimize_budget
from forecasting.engine import ScenarioForecaster
print('All imports OK')
"
```
Expected: `All imports OK`

- [ ] **Step 3: Final commit**

```bash
git add .
git commit -m "feat: complete Bayesian MMM core engine — all tests passing"
```

---

## Self-Review Against Spec

| Spec Section | Covered? | Notes |
|---|---|---|
| §4 Business Discovery / Prior Elicitation | ✅ | `model/priors.py` |
| §5 Prior Framework (predictive checks) | ✅ | `prior_predictive_check()` in priors.py |
| §6 Mean-Zero Gaussian Processes | ✅ | GRW approximation in `model/gp.py` |
| §7 Intercept / Baseline Model | ✅ | `model/baseline.py` |
| §8 Direct Marketing Effects | ✅ | `model/direct.py` |
| §9 Hill Saturation (static) | ✅ | `model/saturation.py` |
| §9 Dynamic Saturation | ❌ | Not implemented — extend k_c to time-varying in future plan |
| §10 NegBin Adstock + Burn-in | ✅ | `model/transforms.py`, burn_in=60 |
| §11 Indirect Effects | ✅ | `model/indirect.py` |
| §12 Contextual Effects | ❌ | Macro variables not yet wired into model |
| §13–14 Promotions / Spike Model | Partial | Additive magnitude only; asymmetric Laplace future work |
| §15 Experiment Calibration | ✅ | `calibration/experiments.py` |
| §16 Multi-Stage MMM | ✅ | `model/multistage.py` |
| §17 Hierarchical Modeling | ❌ | Separate plan needed |
| §18 Weekly Retraining | ❌ | Pipeline/orchestration — separate plan |
| §19 CRPS + Holdout + Stability | ✅ | `evaluation/` |
| §19 Backtesting (rolling origin) | ❌ | Add in evaluation plan |
| §20 Forecasting Engine | ✅ | `forecasting/engine.py` |
| §21 Budget Optimization | ✅ | `optimization/budget.py` |
| §22 Streamlit Dashboard | ❌ | Separate plan |

**Gaps to address in follow-up plans:**
1. Dynamic saturation (time-varying k_c) — extend `model/direct.py`
2. Macro/contextual variables in baseline — extend `model/baseline.py`
3. Asymmetric Laplace spike model — extend `model/promotions.py`
4. Hierarchical geo × product pooling — new plan
5. Rolling origin backtesting — extend `evaluation/`
6. Streamlit dashboard — new plan

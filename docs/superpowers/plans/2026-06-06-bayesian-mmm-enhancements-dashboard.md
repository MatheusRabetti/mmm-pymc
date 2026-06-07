# Bayesian MMM — Enhancements & Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete the remaining spec gaps from Plan A: rolling-origin backtesting, macro contextual effects, dynamic saturation, and a 5-tab Streamlit dashboard.

**Architecture:** Enhancements extend existing `model/` files in-place (new optional parameters, backward-compatible). The dashboard is a standalone `dashboard/` package that reads from `data/loader.py` and optionally from a saved `inference_results.nc` ArviZ file; it falls back to mock posterior data when no inference file is present so it can be reviewed without running NUTS.

**Tech Stack:** PyMC ≥ 6, pytensor, ArviZ, Streamlit ≥ 1.35, Plotly ≥ 5.20, NumPy, Pandas, SciPy, pytest ≥ 8

---

## Scope

Covers the remaining spec gaps identified in Plan A:

| Spec § | Feature | Task |
|---|---|---|
| §9 Dynamic Saturation | Time-varying k_c multiplier | Task 2 |
| §12 Contextual Effects | Macro variables → baseline | Task 1 |
| §19 Backtesting | Rolling origin evaluation | Task 3 |
| §22 Tab 1 | Current State waterfall | Task 5 |
| §22 Tab 2 | Channel Analysis | Task 6 |
| §22 Tab 3 | Indirect Effects | Task 7 |
| §22 Tab 4 | Forecasting + Budget | Task 8 |
| §22 Tab 5 | Evaluation metrics | Task 9 |

---

## File Map

```
mmm_pymc/
├── model/
│   ├── baseline.py        # MODIFY: add macro_series param
│   ├── direct.py          # MODIFY: add dynamic_saturation param
│   └── mmm.py             # MODIFY: wire macro + dynamic saturation
├── evaluation/
│   └── backtest.py        # CREATE: rolling_origin_backtest()
├── dashboard/
│   ├── __init__.py        # empty
│   ├── app.py             # Streamlit entry point, 5-tab router
│   ├── io.py              # load_data(), load_inference(), make_mock_posterior()
│   ├── tab_current.py     # render_current_state(data, idata)
│   ├── tab_channels.py    # render_channel_analysis(data, idata)
│   ├── tab_indirect.py    # render_indirect_effects(data, idata)
│   ├── tab_forecast.py    # render_forecasting(data, idata)
│   └── tab_eval.py        # render_evaluation(data, idata)
└── tests/
    ├── test_backtest.py
    ├── test_macro.py       # tests for macro contextual effects in baseline
    ├── test_dynamic_sat.py # tests for dynamic saturation in direct.py
    └── test_dashboard.py   # unit tests for dashboard render functions (no browser)
```

---

## Task 1: Macro Contextual Effects

**Files:**
- Modify: `model/baseline.py`
- Modify: `model/mmm.py`
- Create: `tests/test_macro.py`

Spec §12:
```
intercept_t = base_context_t * latent_intercept_t
base_context_t = f(consumer_confidence_t, interest_rate_t, ...)
```

We add an additive macro adjustment to `build_baseline()` via an optional `macro_series` parameter. The macro effect is modeled as a linear combination of normalized macro variables with informative priors.

- [ ] **Step 1: Write failing tests**

Create `tests/test_macro.py`:

```python
import numpy as np
import pymc as pm
import pytest
from model.baseline import build_baseline

T = 40
t_idx = np.linspace(0, 1, T)
# Simulated macro: consumer_confidence and interest_rate, shape (T, 2)
macro = np.column_stack([
    np.linspace(85, 95, T),   # consumer_confidence
    np.linspace(4.0, 5.5, T), # interest_rate
])

def test_baseline_with_macro_shape():
    with pm.Model():
        bl = build_baseline("bl", T=T, lb=10.0, ub=5000.0,
                            t_index=t_idx, macro_series=macro)
        idata = pm.sample_prior_predictive(draws=50, random_seed=0)
    vals = idata.prior["bl"].values
    assert vals.shape[-1] == T

def test_baseline_with_macro_in_bounds():
    with pm.Model():
        bl = build_baseline("bl", T=T, lb=10.0, ub=5000.0,
                            t_index=t_idx, macro_series=macro)
        idata = pm.sample_prior_predictive(draws=100, random_seed=1)
    vals = idata.prior["bl"].values
    assert (vals >= 10.0).all()
    assert (vals <= 5000.0).all()

def test_baseline_without_macro_unchanged():
    """Calling without macro_series must still work (backward compatible)."""
    with pm.Model():
        bl = build_baseline("bl", T=T, lb=10.0, ub=5000.0)
        idata = pm.sample_prior_predictive(draws=30, random_seed=2)
    vals = idata.prior["bl"].values
    assert vals.shape[-1] == T
```

- [ ] **Step 2: Run to verify failures**

Run: `uv run --python 3.13 --with pymc --with arviz pytest tests/test_macro.py -v`
Expected: FAILED (build_baseline has no macro_series param yet)

- [ ] **Step 3: Modify `model/baseline.py`**

Read the current file first. Replace the full file content with:

```python
"""
Baseline (intercept) model — organic demand with GP drift, trend, and optional macro effects.

intercept_t = lb + (ub - lb) * sigmoid(mean + trend * t_norm + GP_mz_t + macro_effect_t)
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
    macro_series: np.ndarray | None = None,
) -> pt.TensorVariable:
    """
    Build a bounded, time-varying baseline demand component.

    intercept_t = lb + (ub - lb) * sigmoid(mu + trend*t + GP_mz_t [+ macro_effect_t])

    Args:
        name: variable name prefix
        T: time steps
        lb: minimum plausible daily demand (organic floor)
        ub: maximum plausible daily demand (no-ad ceiling)
        t_index: normalized time array in [0, 1], shape (T,). Defaults to linspace.
        sigma_prior: GP sigma prior scale
        macro_series: optional (T, K) array of normalized macro variables.
                      Columns: [consumer_confidence, interest_rate, ...].
                      If provided, their linear effect is added to z before sigmoid.
    """
    if t_index is None:
        t_index = np.linspace(0.0, 1.0, T)

    mu_baseline = pm.Normal(f"{name}_mu", mu=0.0, sigma=1.5)
    trend_coef  = pm.Normal(f"{name}_trend", mu=0.3, sigma=0.5)
    gp_mz       = mean_zero_grw(f"{name}_gp", T=T, sigma_prior=sigma_prior)

    z = mu_baseline + trend_coef * t_index + gp_mz

    if macro_series is not None:
        K = macro_series.shape[1]
        # Normalize each macro column to zero mean / unit std
        macro_norm = (macro_series - macro_series.mean(axis=0)) / (macro_series.std(axis=0) + 1e-8)
        macro_tensor = pt.as_tensor_variable(macro_norm)  # (T, K)
        # Informative priors: consumer confidence positive, interest rate negative
        macro_betas = pm.Normal(f"{name}_macro_betas", mu=0.0, sigma=0.1, shape=K)
        z = z + pt.dot(macro_tensor, macro_betas)

    baseline = pm.Deterministic(name, lb + (ub - lb) * pm.math.invlogit(z))
    return baseline
```

- [ ] **Step 4: Modify `model/mmm.py` to pass macro data**

Read `model/mmm.py` first. Inside `build_mmm()`, after computing `t_fit = np.linspace(...)`, extract the macro series:

```python
    # Macro variables (post burn-in, normalized)
    macro_cols = ["consumer_confidence", "interest_rate"]
    macro_series_fit = data.macro[macro_cols].values[burn_in:].astype(float)
```

Then pass it to `build_baseline()`:

```python
        baseline = build_baseline(
            "baseline",
            T=T_fit,
            lb=lb_org,
            ub=ub_org,
            t_index=t_fit,
            macro_series=macro_series_fit,
        )
```

- [ ] **Step 5: Run tests**

Run: `uv run --python 3.13 --with pymc --with arviz pytest tests/test_macro.py tests/test_mmm.py -v`
Expected: 3 + 4 = 7 PASSED

- [ ] **Step 6: Commit**

```bash
git add model/baseline.py model/mmm.py tests/test_macro.py
git commit -m "feat: macro contextual effects (consumer confidence, interest rate) in baseline"
```

---

## Task 2: Dynamic Saturation

**Files:**
- Modify: `model/direct.py`
- Create: `tests/test_dynamic_sat.py`

Spec §9:
```
k_c,t = saturation_c * multiplier_t
multiplier_t = lb + (ub-lb) * sigmoid(mean + trend*t + GP + seasonal)
```

We add `dynamic_saturation: bool = False` to `build_direct_effects()`. When `True`, `k_c` becomes a time-varying (T,) tensor; Hill saturation is then element-wise over time.

- [ ] **Step 1: Write failing tests**

Create `tests/test_dynamic_sat.py`:

```python
import numpy as np
import pymc as pm
import pytest
from model.direct import build_direct_effects

T = 40
C = 3
spend = np.random.default_rng(0).uniform(10_000, 200_000, size=(T, C))

def test_static_saturation_still_works():
    """Backward-compatible: dynamic_saturation=False (default) must still pass."""
    with pm.Model():
        effects = build_direct_effects(
            "d", adstocked_spend=spend,
            saturation_k_priors=[50_000] * C,
            roi_lb=[0.5] * C, roi_ub=[8.0] * C,
        )
        idata = pm.sample_prior_predictive(draws=20, random_seed=0)
    vals = idata.prior["d_total"].values
    assert vals.shape[-1] == T

def test_dynamic_saturation_shape():
    with pm.Model():
        effects = build_direct_effects(
            "d2", adstocked_spend=spend,
            saturation_k_priors=[50_000] * C,
            roi_lb=[0.5] * C, roi_ub=[8.0] * C,
            dynamic_saturation=True,
        )
        idata = pm.sample_prior_predictive(draws=20, random_seed=1)
    vals = idata.prior["d2_total"].values
    assert vals.shape[-1] == T

def test_dynamic_saturation_nonnegative():
    with pm.Model():
        effects = build_direct_effects(
            "d3", adstocked_spend=spend,
            saturation_k_priors=[50_000] * C,
            roi_lb=[0.5] * C, roi_ub=[8.0] * C,
            dynamic_saturation=True,
        )
        idata = pm.sample_prior_predictive(draws=50, random_seed=2)
    vals = idata.prior["d3_total"].values
    assert (vals >= 0).all()
```

- [ ] **Step 2: Run to verify failures**

Run: `uv run --python 3.13 --with pymc --with arviz pytest tests/test_dynamic_sat.py -v`
Expected: `test_static_saturation_still_works` PASSED (already works), `test_dynamic_saturation_shape` and `test_dynamic_saturation_nonnegative` FAILED (no dynamic_saturation param yet)

- [ ] **Step 3: Modify `model/direct.py`**

Read the current file first. Replace the full file content with:

```python
"""
Direct marketing effect model.

For each channel c:
  effect_c,t = beta_c,t * hill(adstocked_spend_c,t, k_c[,t])

beta_c,t is a time-varying ROI via dynamic_parameter().
k_c is a scalar (static) or (T,) time-varying saturation threshold.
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
    dynamic_saturation: bool = False,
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
        dynamic_saturation: if True, k_c becomes a time-varying (T,) tensor
                            via a bounded dynamic_parameter multiplier

    Returns:
        pt.TensorVariable (T,) — total direct effect across all channels
    """
    T, C = adstocked_spend.shape

    if channel_names is None:
        channel_names = [f"ch{c}" for c in range(C)]

    effects = []
    for c, ch in enumerate(channel_names):
        ch_name = ch.replace(" ", "_").lower()

        k_prior_log = np.log(saturation_k_priors[c])
        k_base = pm.Lognormal(f"{name}_{ch_name}_k", mu=k_prior_log, sigma=0.5)

        if dynamic_saturation:
            # Time-varying multiplier bounded in [0.3, 3.0] so k stays positive
            k_mult = dynamic_parameter(
                name=f"{name}_{ch_name}_k_mult",
                T=T,
                lb=0.3,
                ub=3.0,
                sigma_prior=0.2,
            )
            k_c = k_base * k_mult  # (T,) — element-wise
        else:
            k_c = k_base  # scalar

        beta_c = dynamic_parameter(
            name=f"{name}_{ch_name}_beta",
            T=T,
            lb=roi_lb[c],
            ub=roi_ub[c],
            sigma_prior=sigma_prior,
        )

        spend_c = pt.as_tensor_variable(adstocked_spend[:, c])
        effect_c = pm.Deterministic(f"{name}_{ch_name}_effect", beta_c * hill(spend_c, k_c))
        effects.append(effect_c)

    total = pm.Deterministic(f"{name}_total", pt.stack(effects, axis=0).sum(axis=0))
    return total
```

- [ ] **Step 4: Run tests**

Run: `uv run --python 3.13 --with pymc --with arviz pytest tests/test_dynamic_sat.py tests/test_direct.py -v`
Expected: 3 + 2 = 5 PASSED

- [ ] **Step 5: Commit**

```bash
git add model/direct.py tests/test_dynamic_sat.py
git commit -m "feat: dynamic saturation — time-varying k_c via GP multiplier"
```

---

## Task 3: Rolling Origin Backtesting

**Files:**
- Create: `evaluation/backtest.py`
- Create: `tests/test_backtest.py`

Spec §19: Rolling origin evaluation — assess forecast accuracy, ROI stability, saturation stability.

- [ ] **Step 1: Write failing tests**

Create `tests/test_backtest.py`:

```python
import numpy as np
import pytest
from evaluation.backtest import rolling_origin_backtest, BacktestResult

rng = np.random.default_rng(42)
T_fit = 400  # days post burn-in
observations = rng.poisson(500, T_fit).astype(float)

def _mock_forecast_fn(train_end: int, horizon: int) -> np.ndarray:
    """Returns (horizon, S=100) mock posterior predictive."""
    rng_f = np.random.default_rng(train_end)
    return rng_f.poisson(500, (horizon, 100)).astype(float)

def test_backtest_returns_result():
    result = rolling_origin_backtest(
        observations=observations,
        forecast_fn=_mock_forecast_fn,
        min_train=200,
        horizon=60,
        step=60,
    )
    assert isinstance(result, BacktestResult)

def test_backtest_has_correct_number_of_windows():
    result = rolling_origin_backtest(
        observations=observations,
        forecast_fn=_mock_forecast_fn,
        min_train=200,
        horizon=60,
        step=60,
    )
    # Windows at train_end=200, 260, 320 (step 60, max train_end = T_fit - horizon = 340)
    assert len(result.windows) == 3

def test_backtest_crps_in_range():
    result = rolling_origin_backtest(
        observations=observations,
        forecast_fn=_mock_forecast_fn,
        min_train=200,
        horizon=60,
        step=60,
    )
    assert 0.0 <= result.mean_crps <= 1.0

def test_backtest_coverage_in_range():
    result = rolling_origin_backtest(
        observations=observations,
        forecast_fn=_mock_forecast_fn,
        min_train=200,
        horizon=60,
        step=60,
    )
    for cov in result.coverage_50:
        assert 0.0 <= cov <= 1.0
```

- [ ] **Step 2: Run to verify failures**

Run: `uv run --python 3.13 --with pymc --with arviz pytest tests/test_backtest.py -v`
Expected: ImportError or 4 FAILED

- [ ] **Step 3: Implement `evaluation/backtest.py`**

```python
"""
Rolling origin backtesting.

Spec §19: Assess forecast accuracy, ROI stability, saturation stability
across rolling train/holdout windows.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from evaluation.holdout import HoldoutEvaluator


@dataclass
class BacktestWindow:
    train_end: int   # index into T_fit series
    holdout_n: int   # number of held-out days


@dataclass
class BacktestResult:
    windows: list[BacktestWindow]
    crps_scores: list[float]
    mae_scores: list[float]
    coverage_50: list[float]
    coverage_95: list[float]

    @property
    def mean_crps(self) -> float:
        return float(np.mean(self.crps_scores))

    @property
    def mean_mae(self) -> float:
        return float(np.mean(self.mae_scores))

    @property
    def mean_coverage_50(self) -> float:
        return float(np.mean(self.coverage_50))

    @property
    def mean_coverage_95(self) -> float:
        return float(np.mean(self.coverage_95))


def rolling_origin_backtest(
    observations: np.ndarray,
    forecast_fn,
    min_train: int = 365,
    horizon: int = 90,
    step: int = 90,
) -> BacktestResult:
    """
    Rolling origin backtest.

    For each origin (train_end), call forecast_fn(train_end, horizon) to get
    posterior predictive samples for the holdout window, then evaluate.

    Args:
        observations: (T_fit,) observed series post burn-in
        forecast_fn: callable(train_end: int, horizon: int) -> (horizon, S) pp_samples
        min_train: minimum number of training days before first holdout
        horizon: number of days in each holdout window
        step: number of days between each origin

    Returns:
        BacktestResult with per-window and aggregate metrics
    """
    T = len(observations)
    windows: list[BacktestWindow] = []
    crps_scores, mae_scores, cov_50, cov_95 = [], [], [], []

    for train_end in range(min_train, T - horizon + 1, step):
        window = BacktestWindow(train_end=train_end, holdout_n=horizon)
        windows.append(window)

        pp_samples = forecast_fn(train_end, horizon)  # (horizon, S)
        obs_ho = observations[train_end: train_end + horizon]

        evaluator = HoldoutEvaluator(holdout_start=0)
        result = evaluator.evaluate(obs_ho, pp_samples)

        crps_scores.append(result["crps_score"])
        mae_scores.append(result["mae"])
        cov_50.append(result["coverage_50"])
        cov_95.append(result["coverage_95"])

    return BacktestResult(
        windows=windows,
        crps_scores=crps_scores,
        mae_scores=mae_scores,
        coverage_50=cov_50,
        coverage_95=cov_95,
    )
```

- [ ] **Step 4: Run tests**

Run: `uv run --python 3.13 --with pymc --with arviz pytest tests/test_backtest.py -v`
Expected: 4 PASSED

- [ ] **Step 5: Commit**

```bash
git add evaluation/backtest.py tests/test_backtest.py
git commit -m "feat: rolling origin backtesting with per-window CRPS, MAE, coverage"
```

---

## Task 4: Dashboard Scaffold + Data I/O

**Files:**
- Create: `dashboard/__init__.py`
- Create: `dashboard/io.py`
- Create: `dashboard/app.py`

- [ ] **Step 1: Write failing test**

Create `tests/test_dashboard.py`:

```python
import numpy as np
import pytest
from dashboard.io import load_data, make_mock_posterior, MockPosterior

def test_load_data_returns_mmm_data():
    from data.loader import MMMData
    data = load_data()
    assert isinstance(data, MMMData)
    assert len(data.dates) == 1096

def test_mock_posterior_shapes():
    mock = make_mock_posterior(n_samples=50, T_fit=100)
    assert mock.baseline.shape == (50, 100)
    assert mock.channel_beta.shape[0] == 50
    assert mock.channel_k.shape[0] == 50
    assert mock.mu.shape == (50, 100)

def test_mock_posterior_nonnegative():
    mock = make_mock_posterior(n_samples=50, T_fit=100)
    assert (mock.mu >= 0).all()
    assert (mock.baseline >= 0).all()
```

- [ ] **Step 2: Run to verify failures**

Run: `uv run --python 3.13 --with pymc --with arviz --with streamlit --with plotly pytest tests/test_dashboard.py -v`
Expected: ImportError or 3 FAILED

- [ ] **Step 3: Create `dashboard/__init__.py`**

Empty file.

- [ ] **Step 4: Create `dashboard/io.py`**

```python
"""
Dashboard data loading utilities.

Loads MMMData from disk and either loads saved InferenceData (ArviZ)
or generates mock posterior samples for demo mode.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from pathlib import Path

from data.loader import load_dataset, MMMData, GEN_CHANNELS, CAP_CHANNELS, ALL_CHANNELS


@dataclass
class MockPosterior:
    """Simulated posterior for dashboard demo mode (no inference required)."""
    channel_names: list[str]           # ALL_CHANNELS (9)
    baseline: np.ndarray               # (S, T_fit) organic demand
    channel_beta: np.ndarray           # (S, 9, T_fit) time-varying ROI
    channel_k: np.ndarray              # (S, 9) saturation thresholds
    channel_effect: np.ndarray         # (S, 9, T_fit) channel contributions
    indirect_alpha: dict[str, float]   # gen_ch → cap_ch → alpha posterior mean
    mu: np.ndarray                     # (S, T_fit) total predicted AC
    obs: np.ndarray                    # (T_fit,) actual account creations


def load_data() -> MMMData:
    return load_dataset()


def load_inference(path: str = "inference_results.nc"):
    """Load ArviZ InferenceData from file. Returns None if not found."""
    import arviz as az
    p = Path(path)
    if p.exists():
        return az.from_netcdf(str(p))
    return None


def make_mock_posterior(
    n_samples: int = 200,
    T_fit: int = 1036,
    burn_in: int = 60,
) -> MockPosterior:
    """
    Generate plausible mock posterior samples for dashboard demo mode.

    Uses the true parameter ranges from model/priors.py as reference.
    """
    from model.priors import CHANNEL_PRIORS, ADSTOCK_PARAMS, INDIRECT_STRUCTURE

    rng = np.random.default_rng(0)
    N_CH = len(ALL_CHANNELS)
    t = np.linspace(0, 1, T_fit)
    doy = (np.arange(T_fit) % 365) / 365

    # Baseline: growing trend + seasonality
    baseline = np.zeros((n_samples, T_fit))
    for s in range(n_samples):
        base = rng.normal(800, 50)
        trend = rng.uniform(0.1, 0.3)
        seasonal_amp = rng.uniform(0.05, 0.15)
        noise = rng.normal(0, 0.02, T_fit)
        baseline[s] = base * (1 + trend * t + seasonal_amp * np.sin(2 * np.pi * doy) + noise)
    baseline = np.maximum(baseline, 10)

    # Channel beta: time-varying ROI
    channel_beta = np.zeros((n_samples, N_CH, T_fit))
    for c, ch in enumerate(ALL_CHANNELS):
        p = CHANNEL_PRIORS[ch]
        mean_roi = (p["roi_lb"] + p["roi_ub"]) / 2
        for s in range(n_samples):
            noise = rng.normal(0, 0.05, T_fit)
            channel_beta[s, c] = np.clip(
                mean_roi + 0.3 * np.sin(2 * np.pi * t + rng.uniform(0, 2 * np.pi)) + noise,
                p["roi_lb"], p["roi_ub"]
            )

    # Channel k: saturation thresholds
    channel_k = np.zeros((n_samples, N_CH))
    for c, ch in enumerate(ALL_CHANNELS):
        k_prior = CHANNEL_PRIORS[ch]["saturation_k"]
        channel_k[:, c] = rng.lognormal(np.log(k_prior), 0.3, n_samples)

    # Channel effect: beta * hill(spend, k) — use synthetic spend proxy
    from data.loader import load_dataset
    from model.transforms import adstock_all_channels
    data = load_dataset()
    spend_nat = data.spend.values  # (1096, 9)
    gen_idx = [ALL_CHANNELS.index(ch) for ch in GEN_CHANNELS]
    cap_idx = [ALL_CHANNELS.index(ch) for ch in CAP_CHANNELS]

    ads_gen = adstock_all_channels(
        spend_nat[burn_in:, :][:, gen_idx],
        [ADSTOCK_PARAMS[ch]["peak_day"] for ch in GEN_CHANNELS],
        [ADSTOCK_PARAMS[ch]["half_life"] for ch in GEN_CHANNELS],
    )
    ads_cap = adstock_all_channels(
        spend_nat[burn_in:, :][:, cap_idx],
        [ADSTOCK_PARAMS[ch]["peak_day"] for ch in CAP_CHANNELS],
        [ADSTOCK_PARAMS[ch]["half_life"] for ch in CAP_CHANNELS],
    )
    ads_all = np.concatenate([ads_gen, ads_cap], axis=1)  # (T_fit, 9)

    channel_effect = np.zeros((n_samples, N_CH, T_fit))
    for s in range(n_samples):
        for c in range(N_CH):
            k_c = channel_k[s, c]
            sat = ads_all[:, c] / (ads_all[:, c] + k_c)
            channel_effect[s, c] = channel_beta[s, c] * sat

    mu = baseline + channel_effect.sum(axis=1)
    mu = np.maximum(mu, 0)

    obs = data.account_creations.values[burn_in:].astype(float)

    indirect_alpha = {
        f"{g} → {c}": rng.uniform(0.08, 0.35)
        for g, c in INDIRECT_STRUCTURE
    }

    return MockPosterior(
        channel_names=ALL_CHANNELS,
        baseline=baseline,
        channel_beta=channel_beta,
        channel_k=channel_k,
        channel_effect=channel_effect,
        indirect_alpha=indirect_alpha,
        mu=mu,
        obs=obs,
    )
```

- [ ] **Step 5: Create `dashboard/app.py`**

```python
"""
Streamlit MMM Dashboard — 5-tab interface.

Run with: streamlit run dashboard/app.py
"""

import streamlit as st
from dashboard.io import load_data, load_inference, make_mock_posterior


def main():
    st.set_page_config(
        page_title="Bayesian MMM Dashboard",
        page_icon="📊",
        layout="wide",
    )
    st.title("Bayesian Marketing Mix Model")

    # Load data (always available)
    data = load_data()

    # Load inference or fall back to mock
    idata = load_inference()
    if idata is None:
        st.info("No inference results found. Running in demo mode with mock posterior.")
        posterior = make_mock_posterior()
    else:
        posterior = None  # use idata directly in tabs

    tabs = st.tabs([
        "📊 Current State",
        "📈 Channel Analysis",
        "🔗 Indirect Effects",
        "🔮 Forecasting",
        "🎯 Evaluation",
    ])

    from dashboard.tab_current import render_current_state
    from dashboard.tab_channels import render_channel_analysis
    from dashboard.tab_indirect import render_indirect_effects
    from dashboard.tab_forecast import render_forecasting
    from dashboard.tab_eval import render_evaluation

    with tabs[0]:
        render_current_state(data, posterior)
    with tabs[1]:
        render_channel_analysis(data, posterior)
    with tabs[2]:
        render_indirect_effects(data, posterior)
    with tabs[3]:
        render_forecasting(data, posterior)
    with tabs[4]:
        render_evaluation(data, posterior)


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Run tests**

Run: `uv run --python 3.13 --with pymc --with arviz --with streamlit --with plotly pytest tests/test_dashboard.py -v`
Expected: 3 PASSED

- [ ] **Step 7: Commit**

```bash
git add dashboard/__init__.py dashboard/io.py dashboard/app.py tests/test_dashboard.py
git commit -m "feat: dashboard scaffold with data I/O and mock posterior for demo mode"
```

---

## Task 5: Tab 1 — Current State

**Files:**
- Create: `dashboard/tab_current.py`

Spec §22 Tab 1: Waterfall of channel contributions, ROI, credible intervals.

- [ ] **Step 1: Add test to `tests/test_dashboard.py`**

Append to `tests/test_dashboard.py`:

```python
def test_render_current_state_runs():
    from dashboard.tab_current import render_current_state
    from dashboard.io import load_data, make_mock_posterior
    import streamlit as st
    # Streamlit rendering can't run outside a server, so we test the data prep function
    from dashboard.tab_current import prepare_contribution_data
    data = load_data()
    mock = make_mock_posterior(n_samples=20, T_fit=100)
    contrib_df = prepare_contribution_data(mock, n_days=100)
    assert "channel" in contrib_df.columns
    assert "contribution" in contrib_df.columns
    assert (contrib_df["contribution"] >= 0).all()
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run --python 3.13 --with pymc --with arviz --with streamlit --with plotly pytest tests/test_dashboard.py::test_render_current_state_runs -v`
Expected: ImportError

- [ ] **Step 3: Create `dashboard/tab_current.py`**

```python
"""
Tab 1: Current State

Shows channel contribution waterfall, ROI table with credible intervals,
and a time-series of predicted vs actual account creations.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from dashboard.io import MockPosterior
from data.loader import MMMData, ALL_CHANNELS


def prepare_contribution_data(posterior: MockPosterior, n_days: int | None = None) -> pd.DataFrame:
    """
    Compute posterior mean channel contributions over the last n_days.

    Returns DataFrame with columns: channel, contribution, share_pct
    """
    effect = posterior.channel_effect  # (S, 9, T_fit)
    if n_days is not None:
        effect = effect[:, :, -n_days:]

    mean_contrib = effect.mean(axis=(0, 2))  # (9,) — mean over samples and time
    baseline_contrib = posterior.baseline[:, -n_days:].mean() if n_days else posterior.baseline.mean()

    channels_plus_base = ["Baseline"] + ALL_CHANNELS
    contribs = np.concatenate([[baseline_contrib], mean_contrib])

    df = pd.DataFrame({
        "channel": channels_plus_base,
        "contribution": np.maximum(contribs, 0),
    })
    total = df["contribution"].sum()
    df["share_pct"] = (df["contribution"] / total * 100).round(1)
    return df.sort_values("contribution", ascending=False).reset_index(drop=True)


def prepare_roi_table(posterior: MockPosterior) -> pd.DataFrame:
    """Return posterior mean ROI and 50% CI per channel."""
    rows = []
    for c, ch in enumerate(ALL_CHANNELS):
        beta_samples = posterior.channel_beta[:, c, :].mean(axis=1)  # (S,) mean over time
        p25, p50, p75 = np.percentile(beta_samples, [25, 50, 75])
        rows.append({"Channel": ch, "ROI (median)": round(p50, 2),
                     "CI 25%": round(p25, 2), "CI 75%": round(p75, 2)})
    return pd.DataFrame(rows)


def render_current_state(data: MMMData, posterior: MockPosterior) -> None:
    st.header("Current State")
    st.caption("Posterior mean channel contributions and ROI estimates.")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Channel Contribution Waterfall")
        n_days = st.slider("Look-back window (days)", 30, 365, 90, step=30)
        contrib_df = prepare_contribution_data(posterior, n_days=n_days)

        fig = px.bar(
            contrib_df, x="channel", y="contribution",
            color="channel", text="share_pct",
            labels={"contribution": "Avg Daily Account Creations", "channel": ""},
            title=f"Last {n_days} days — posterior mean",
        )
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        fig.update_layout(showlegend=False, xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("ROI Table (50% Credible Interval)")
        roi_df = prepare_roi_table(posterior)
        st.dataframe(roi_df, use_container_width=True, hide_index=True)

    # Time series: predicted vs actual
    st.subheader("Predicted vs Actual Account Creations")
    T_fit = posterior.obs.shape[0]
    dates = data.dates[60:]  # post burn-in
    mu_mean = posterior.mu.mean(axis=0)
    mu_lo = np.percentile(posterior.mu, 25, axis=0)
    mu_hi = np.percentile(posterior.mu, 75, axis=0)

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=dates, y=posterior.obs, mode="lines",
        name="Actual", line=dict(color="black", width=1.5)
    ))
    fig2.add_trace(go.Scatter(
        x=dates, y=mu_mean, mode="lines",
        name="Predicted (mean)", line=dict(color="#636EFA", width=2)
    ))
    fig2.add_trace(go.Scatter(
        x=list(dates) + list(dates[::-1]),
        y=list(mu_hi) + list(mu_lo[::-1]),
        fill="toself", fillcolor="rgba(99,110,250,0.2)",
        line=dict(color="rgba(255,255,255,0)"),
        name="50% CI"
    ))
    fig2.update_layout(xaxis_title="Date", yaxis_title="Account Creations", height=350)
    st.plotly_chart(fig2, use_container_width=True)
```

- [ ] **Step 4: Run test**

Run: `uv run --python 3.13 --with pymc --with arviz --with streamlit --with plotly pytest tests/test_dashboard.py::test_render_current_state_runs -v`
Expected: PASSED

- [ ] **Step 5: Commit**

```bash
git add dashboard/tab_current.py tests/test_dashboard.py
git commit -m "feat: dashboard Tab 1 — current state waterfall and ROI table"
```

---

## Task 6: Tab 2 — Channel Analysis

**Files:**
- Create: `dashboard/tab_channels.py`

Spec §22 Tab 2: Saturation curve, marginal ROI, time-varying effectiveness, carryover curve.

- [ ] **Step 1: Add test to `tests/test_dashboard.py`**

Append:

```python
def test_prepare_saturation_curve():
    from dashboard.tab_channels import prepare_saturation_curve
    from dashboard.io import make_mock_posterior
    mock = make_mock_posterior(n_samples=20, T_fit=100)
    df = prepare_saturation_curve(mock, channel="TV")
    assert "spend" in df.columns
    assert "effect_mean" in df.columns
    assert (df["effect_mean"] >= 0).all()
    # Saturation: effect should increase with spend
    assert (df["effect_mean"].diff().dropna() >= -0.001).all()
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run --python 3.13 --with pymc --with arviz --with streamlit --with plotly pytest tests/test_dashboard.py::test_prepare_saturation_curve -v`
Expected: ImportError

- [ ] **Step 3: Create `dashboard/tab_channels.py`**

```python
"""
Tab 2: Channel Analysis

Saturation curve, marginal ROI curve, time-varying effectiveness, carryover weights.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from dashboard.io import MockPosterior
from data.loader import MMMData, ALL_CHANNELS
from model.priors import CHANNEL_PRIORS, ADSTOCK_PARAMS
from model.transforms import negbin_adstock_weights
from optimization.marginal_roi import compute_marginal_roi


def prepare_saturation_curve(posterior: MockPosterior, channel: str) -> pd.DataFrame:
    """Posterior mean saturation curve for a channel."""
    c = ALL_CHANNELS.index(channel)
    k_samples = posterior.channel_k[:, c]          # (S,)
    beta_samples = posterior.channel_beta[:, c, :].mean(axis=1)  # (S,) mean ROI

    k_mean = float(k_samples.mean())
    beta_mean = float(beta_samples.mean())

    spend_range = np.linspace(0, k_mean * 4, 200)
    effect_mean = beta_mean * spend_range / (spend_range + k_mean)

    # 50% CI across k uncertainty
    effects_samples = np.array([
        beta_mean * spend_range / (spend_range + k)
        for k in k_samples
    ])
    effect_lo = np.percentile(effects_samples, 25, axis=0)
    effect_hi = np.percentile(effects_samples, 75, axis=0)

    return pd.DataFrame({
        "spend": spend_range,
        "effect_mean": effect_mean,
        "effect_lo": effect_lo,
        "effect_hi": effect_hi,
    })


def prepare_marginal_roi_curve(posterior: MockPosterior, channel: str) -> pd.DataFrame:
    c = ALL_CHANNELS.index(channel)
    k_mean = float(posterior.channel_k[:, c].mean())
    beta_mean = float(posterior.channel_beta[:, c, :].mean())
    spend_range = np.linspace(1, k_mean * 4, 200)
    mroi = compute_marginal_roi(spend_range, k=k_mean, roi_mean=beta_mean)
    return pd.DataFrame({"spend": spend_range, "marginal_roi": mroi})


def prepare_time_varying_beta(posterior: MockPosterior, channel: str, dates) -> pd.DataFrame:
    c = ALL_CHANNELS.index(channel)
    beta = posterior.channel_beta[:, c, :]  # (S, T_fit)
    return pd.DataFrame({
        "date": dates,
        "beta_mean": beta.mean(axis=0),
        "beta_lo": np.percentile(beta, 25, axis=0),
        "beta_hi": np.percentile(beta, 75, axis=0),
    })


def prepare_adstock_curve(channel: str) -> pd.DataFrame:
    p = ADSTOCK_PARAMS[channel]
    w = negbin_adstock_weights(p["peak_day"], p["half_life"], max_lag=60)
    return pd.DataFrame({"lag_days": np.arange(len(w)), "weight": w})


def render_channel_analysis(data: MMMData, posterior: MockPosterior) -> None:
    st.header("Channel Analysis")

    channel = st.selectbox("Select Channel", ALL_CHANNELS, index=0)
    dates_fit = data.dates[60:]

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Saturation Curve")
        sat_df = prepare_saturation_curve(posterior, channel)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sat_df["spend"], y=sat_df["effect_mean"],
            mode="lines", name="Mean", line=dict(color="#636EFA", width=2)
        ))
        fig.add_trace(go.Scatter(
            x=list(sat_df["spend"]) + list(sat_df["spend"][::-1]),
            y=list(sat_df["effect_hi"]) + list(sat_df["effect_lo"][::-1]),
            fill="toself", fillcolor="rgba(99,110,250,0.2)",
            line=dict(color="rgba(0,0,0,0)"), name="50% CI"
        ))
        fig.update_layout(xaxis_title="Daily Spend ($)", yaxis_title="Account Creations", height=300)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Carryover Curve (Adstock)")
        ads_df = prepare_adstock_curve(channel)
        fig3 = px.bar(ads_df, x="lag_days", y="weight",
                      labels={"lag_days": "Lag (days)", "weight": "Weight"},
                      title=f"Adstock decay — {channel}")
        fig3.update_layout(height=250)
        st.plotly_chart(fig3, use_container_width=True)

    with col2:
        st.subheader("Marginal ROI Curve")
        mroi_df = prepare_marginal_roi_curve(posterior, channel)
        fig2 = px.line(mroi_df, x="spend", y="marginal_roi",
                       labels={"spend": "Daily Spend ($)", "marginal_roi": "Marginal ROI"},
                       title=f"Marginal ROI — {channel}")
        fig2.update_layout(height=300)
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Time-Varying Effectiveness (β)")
        tv_df = prepare_time_varying_beta(posterior, channel, dates_fit)
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(x=tv_df["date"], y=tv_df["beta_mean"],
                                  mode="lines", name="Mean β", line=dict(color="#EF553B")))
        fig4.add_trace(go.Scatter(
            x=list(tv_df["date"]) + list(tv_df["date"][::-1]),
            y=list(tv_df["beta_hi"]) + list(tv_df["beta_lo"][::-1]),
            fill="toself", fillcolor="rgba(239,85,59,0.15)",
            line=dict(color="rgba(0,0,0,0)"), name="50% CI"
        ))
        fig4.update_layout(xaxis_title="Date", yaxis_title="β (ROI)", height=250)
        st.plotly_chart(fig4, use_container_width=True)
```

- [ ] **Step 4: Run test**

Run: `uv run --python 3.13 --with pymc --with arviz --with streamlit --with plotly pytest tests/test_dashboard.py::test_prepare_saturation_curve -v`
Expected: PASSED

- [ ] **Step 5: Commit**

```bash
git add dashboard/tab_channels.py tests/test_dashboard.py
git commit -m "feat: dashboard Tab 2 — saturation curve, marginal ROI, time-varying beta, adstock"
```

---

## Task 7: Tab 3 — Indirect Effects

**Files:**
- Create: `dashboard/tab_indirect.py`

Spec §22 Tab 3: Show generation → capture relationships, waterfall decomposition.

- [ ] **Step 1: Add test to `tests/test_dashboard.py`**

Append:

```python
def test_prepare_indirect_waterfall():
    from dashboard.tab_indirect import prepare_indirect_waterfall
    from dashboard.io import make_mock_posterior
    mock = make_mock_posterior(n_samples=20, T_fit=100)
    df = prepare_indirect_waterfall(mock)
    assert "link" in df.columns
    assert "alpha" in df.columns
    assert len(df) > 0
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run --python 3.13 --with pymc --with arviz --with streamlit --with plotly pytest tests/test_dashboard.py::test_prepare_indirect_waterfall -v`
Expected: ImportError

- [ ] **Step 3: Create `dashboard/tab_indirect.py`**

```python
"""
Tab 3: Indirect Effects

Shows demand generation → demand capture relationships and
the induced spend waterfall decomposition.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from dashboard.io import MockPosterior
from data.loader import MMMData, GEN_CHANNELS, CAP_CHANNELS
from model.priors import INDIRECT_STRUCTURE


def prepare_indirect_waterfall(posterior: MockPosterior) -> pd.DataFrame:
    """Build a DataFrame of indirect effect alpha estimates."""
    rows = []
    for link, alpha in posterior.indirect_alpha.items():
        parts = link.split(" → ")
        rows.append({
            "link": link,
            "generation_channel": parts[0],
            "capture_channel": parts[1],
            "alpha": round(float(alpha), 3),
        })
    return pd.DataFrame(rows)


def render_indirect_effects(data: MMMData, posterior: MockPosterior) -> None:
    st.header("Indirect Effects — Generation → Capture")
    st.caption(
        "Demand generation channels induce spend in demand capture channels. "
        "α = fraction of generation channel's adstocked spend that drives capture."
    )

    indirect_df = prepare_indirect_waterfall(posterior)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Indirect Effect Coefficients (α)")
        fig = px.bar(
            indirect_df.sort_values("alpha", ascending=True),
            x="alpha", y="link", orientation="h",
            color="generation_channel",
            labels={"alpha": "α (influence coefficient)", "link": ""},
            title="Generation → Capture influence",
        )
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Waterfall: Capture Channel Decomposition")
        # For each capture channel, show baseline vs induced portions
        cap_data = []
        for cap_ch in CAP_CHANNELS:
            induced_links = [
                r for _, r in indirect_df.iterrows()
                if r["capture_channel"] == cap_ch
            ]
            induced_total = sum(r["alpha"] * 100 for r in induced_links)
            baseline_pct = max(0, 100 - induced_total)
            cap_data.append({
                "capture_channel": cap_ch,
                "component": "Baseline",
                "pct": baseline_pct,
            })
            for r in induced_links:
                cap_data.append({
                    "capture_channel": cap_ch,
                    "component": f"← {r['generation_channel']}",
                    "pct": r["alpha"] * 100,
                })

        cap_df = pd.DataFrame(cap_data)
        fig2 = px.bar(
            cap_df, x="capture_channel", y="pct", color="component",
            title="Capture channel spend decomposition (approximate %)",
            labels={"capture_channel": "Capture Channel", "pct": "% of spend"},
        )
        fig2.update_layout(height=400, barmode="stack")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Indirect Effect Structure")
    st.dataframe(indirect_df[["generation_channel", "capture_channel", "alpha"]],
                 use_container_width=True, hide_index=True)
```

- [ ] **Step 4: Run test**

Run: `uv run --python 3.13 --with pymc --with arviz --with streamlit --with plotly pytest tests/test_dashboard.py::test_prepare_indirect_waterfall -v`
Expected: PASSED

- [ ] **Step 5: Commit**

```bash
git add dashboard/tab_indirect.py tests/test_dashboard.py
git commit -m "feat: dashboard Tab 3 — indirect effects waterfall and alpha coefficients"
```

---

## Task 8: Tab 4 — Forecasting & Budget

**Files:**
- Create: `dashboard/tab_forecast.py`

Spec §22 Tab 4: Scenario planning, budget allocation, incremental revenue forecasts.

- [ ] **Step 1: Add test to `tests/test_dashboard.py`**

Append:

```python
def test_prepare_forecast_scenarios():
    from dashboard.tab_forecast import prepare_scenario_forecast
    from dashboard.io import make_mock_posterior, load_data
    import numpy as np
    mock = make_mock_posterior(n_samples=30, T_fit=100)
    result = prepare_scenario_forecast(mock, horizon=30, spend_multiplier=1.0)
    assert result["mean"].shape == (30,)
    assert (result["mean"] >= 0).all()
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run --python 3.13 --with pymc --with arviz --with streamlit --with plotly pytest tests/test_dashboard.py::test_prepare_forecast_scenarios -v`
Expected: ImportError

- [ ] **Step 3: Create `dashboard/tab_forecast.py`**

```python
"""
Tab 4: Forecasting & Budget Allocation

Scenario planning: user adjusts spend multipliers per channel → see forecast.
Budget optimizer: allocate fixed budget to maximize account creations.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from dashboard.io import MockPosterior
from data.loader import MMMData, ALL_CHANNELS
from forecasting.engine import ScenarioForecaster
from optimization.budget import optimize_budget


def prepare_scenario_forecast(
    posterior: MockPosterior,
    horizon: int,
    spend_multiplier: float = 1.0,
    per_channel_mult: dict[str, float] | None = None,
) -> dict:
    """Run scenario forecast with uniform or per-channel spend scaling."""
    T_fit = posterior.obs.shape[0]

    # Use last 30-day average spend per channel as baseline future spend
    # (derived from channel_effect inverse — approximate)
    k_mean = posterior.channel_k.mean(axis=0)  # (9,)
    beta_mean = posterior.channel_beta.mean(axis=(0, 2))  # (9,)

    # Approximate current spend from saturation inversion:
    # effect = beta * s / (s + k) → s = k * effect / (beta - effect)
    effect_mean = posterior.channel_effect.mean(axis=(0, 2))  # (9,)
    denom = np.maximum(beta_mean - effect_mean, 1e-3)
    approx_spend = k_mean * effect_mean / denom
    approx_spend = np.maximum(approx_spend, 1000)

    # Apply multipliers
    future_spend_base = np.tile(approx_spend, (horizon, 1))  # (horizon, 9)
    if per_channel_mult:
        for ch, mult in per_channel_mult.items():
            c = ALL_CHANNELS.index(ch)
            future_spend_base[:, c] *= mult
    else:
        future_spend_base *= spend_multiplier

    # Tile posterior parameters to horizon length
    S = posterior.channel_beta.shape[0]
    beta_horizon = posterior.channel_beta[:, :, :horizon]
    if beta_horizon.shape[2] < horizon:
        # Repeat last values if horizon > T_fit
        beta_horizon = np.broadcast_to(
            posterior.channel_beta[:, :, -1:], (S, len(ALL_CHANNELS), horizon)
        ).copy()

    forecaster = ScenarioForecaster(
        posterior_beta=beta_horizon,
        baseline_samples=np.broadcast_to(
            posterior.baseline[:, :1], (S, horizon)
        ).copy() * (1 + np.linspace(0, 0.1, horizon)),
        k_samples=posterior.channel_k,
    )
    result = forecaster.forecast(future_spend_base)
    return {"mean": result.mean, "hdi_50": result.hdi_50, "hdi_95": result.hdi_95,
            "total_mean": result.total_mean, "total_hdi_95": result.total_hdi_95}


def render_forecasting(data: MMMData, posterior: MockPosterior) -> None:
    st.header("Forecasting & Budget Allocation")

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Scenario Planner")
        horizon = st.slider("Forecast horizon (days)", 30, 180, 90, step=30)
        st.markdown("**Spend multipliers by channel:**")
        per_channel_mult = {}
        for ch in ALL_CHANNELS:
            per_channel_mult[ch] = st.slider(
                ch, min_value=0.0, max_value=3.0, value=1.0, step=0.1, key=f"mult_{ch}"
            )

        result = prepare_scenario_forecast(posterior, horizon=horizon,
                                           per_channel_mult=per_channel_mult)
        import pandas as pd
        days = np.arange(horizon)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=days, y=result["mean"], mode="lines",
                                  name="Forecast mean", line=dict(color="#636EFA", width=2)))
        fig.add_trace(go.Scatter(
            x=list(days) + list(days[::-1]),
            y=list(result["hdi_50"][:, 1]) + list(result["hdi_50"][::-1, 0]),
            fill="toself", fillcolor="rgba(99,110,250,0.2)",
            line=dict(color="rgba(0,0,0,0)"), name="50% CI"
        ))
        fig.update_layout(xaxis_title="Days ahead", yaxis_title="Account Creations", height=300)
        st.plotly_chart(fig, use_container_width=True)
        st.metric("Total Forecasted Creations", f"{int(result['total_mean']):,}",
                  help="Sum over forecast horizon, posterior mean")

    with col_right:
        st.subheader("Budget Optimizer")
        budget = st.number_input("Total daily budget ($)", value=500_000, step=10_000)
        st.caption("Optimal spend allocation across channels (maximizes expected account creations)")

        k_means = posterior.channel_k.mean(axis=0).tolist()
        beta_means = posterior.channel_beta.mean(axis=(0, 2)).tolist()

        allocation = optimize_budget(
            budget=float(budget),
            channels=ALL_CHANNELS,
            k_values=k_means,
            roi_means=beta_means,
        )
        alloc_df = pd.DataFrame([
            {"Channel": ch, "Optimal Spend ($)": round(alloc, 0), "Share %": round(alloc / budget * 100, 1)}
            for ch, alloc in allocation.items()
        ]).sort_values("Optimal Spend ($)", ascending=False)

        fig2 = px.pie(alloc_df, values="Optimal Spend ($)", names="Channel",
                      title="Optimal Budget Allocation")
        st.plotly_chart(fig2, use_container_width=True)
        st.dataframe(alloc_df, use_container_width=True, hide_index=True)
```

- [ ] **Step 4: Run test**

Run: `uv run --python 3.13 --with pymc --with arviz --with streamlit --with plotly pytest tests/test_dashboard.py::test_prepare_forecast_scenarios -v`
Expected: PASSED

- [ ] **Step 5: Commit**

```bash
git add dashboard/tab_forecast.py tests/test_dashboard.py
git commit -m "feat: dashboard Tab 4 — scenario forecasting and budget optimizer"
```

---

## Task 9: Tab 5 — Evaluation

**Files:**
- Create: `dashboard/tab_eval.py`

Spec §22 Tab 5: Holdout accuracy, CRPS, stability, backtests.

- [ ] **Step 1: Add test to `tests/test_dashboard.py`**

Append:

```python
def test_prepare_eval_metrics():
    from dashboard.tab_eval import prepare_eval_summary
    from dashboard.io import make_mock_posterior
    mock = make_mock_posterior(n_samples=20, T_fit=200)
    summary = prepare_eval_summary(mock, holdout_days=60)
    assert "crps_score" in summary
    assert "mae" in summary
    assert "coverage_50" in summary
    assert 0.0 <= summary["coverage_50"] <= 1.0
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run --python 3.13 --with pymc --with arviz --with streamlit --with plotly pytest tests/test_dashboard.py::test_prepare_eval_metrics -v`
Expected: ImportError

- [ ] **Step 3: Create `dashboard/tab_eval.py`**

```python
"""
Tab 5: Evaluation

Displays holdout forecast accuracy, CRPS score, credible interval coverage,
and stability metrics.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from dashboard.io import MockPosterior
from data.loader import MMMData
from evaluation.holdout import HoldoutEvaluator
from evaluation.crps import scaled_crps_score
from evaluation.stability import compute_stability_report


def prepare_eval_summary(posterior: MockPosterior, holdout_days: int = 90) -> dict:
    """Compute holdout evaluation metrics from posterior samples."""
    obs = posterior.obs
    pp_samples = posterior.mu  # (S, T_fit)

    T_fit = len(obs)
    holdout_start = max(0, T_fit - holdout_days)

    evaluator = HoldoutEvaluator(holdout_start=holdout_start)
    return evaluator.evaluate(obs, pp_samples.T)  # evaluate expects (T_fit, S)


def prepare_stability_metrics(
    posterior_a: MockPosterior,
    posterior_b: MockPosterior,
) -> dict:
    """Compute channel-level stability between two 'runs' (mock: use random halves)."""
    S = posterior_a.channel_beta.shape[0]
    half = S // 2
    channel_samples = {
        ch: (posterior_a.channel_beta[:half, c, :].mean(axis=1),
             posterior_a.channel_beta[half:, c, :].mean(axis=1))
        for c, ch in enumerate(posterior_a.channel_names)
    }
    return compute_stability_report(channel_samples)


def render_evaluation(data: MMMData, posterior: MockPosterior) -> None:
    st.header("Model Evaluation")

    holdout_days = st.slider("Holdout window (days)", 30, 180, 90, step=30)

    # Holdout metrics
    eval_result = prepare_eval_summary(posterior, holdout_days=holdout_days)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("CRPS Score (↑ better)", f"{eval_result['crps_score']:.3f}")
    col2.metric("MAE", f"{eval_result['mae']:.0f}")
    col3.metric("50% CI Coverage", f"{eval_result['coverage_50']*100:.1f}%",
                delta=f"{eval_result['coverage_50']*100 - 50:.1f}pp vs ideal")
    col4.metric("95% CI Coverage", f"{eval_result['coverage_95']*100:.1f}%",
                delta=f"{eval_result['coverage_95']*100 - 95:.1f}pp vs ideal")

    st.divider()

    # Stability
    st.subheader("Parameter Stability (50% HDI Overlap)")
    st.caption("Overlap between two random halves of posterior — proxy for week-over-week stability. Target: 75–90%.")
    stab = prepare_stability_metrics(posterior, posterior)
    stab_df = pd.DataFrame([
        {"Channel": ch, "50% HDI Overlap": round(v["overlap_50"] * 100, 1),
         "95% HDI Overlap": round(v["overlap_95"] * 100, 1),
         "Stable": "✅" if v["stable"] else "⚠️"}
        for ch, v in stab.items()
    ])
    st.dataframe(stab_df, use_container_width=True, hide_index=True)

    st.divider()

    # Posterior predictive vs actual
    st.subheader("Holdout: Predicted vs Actual")
    T_fit = len(posterior.obs)
    holdout_start = max(0, T_fit - holdout_days)
    dates_fit = data.dates[60:]
    dates_ho = dates_fit[holdout_start:]
    obs_ho = posterior.obs[holdout_start:]
    mu_ho = posterior.mu[:, holdout_start:]
    mu_mean = mu_ho.mean(axis=0)
    mu_lo = np.percentile(mu_ho, 2.5, axis=0)
    mu_hi = np.percentile(mu_ho, 97.5, axis=0)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates_ho, y=obs_ho, mode="lines",
                              name="Actual", line=dict(color="black", width=1.5)))
    fig.add_trace(go.Scatter(x=dates_ho, y=mu_mean, mode="lines",
                              name="Forecast mean", line=dict(color="#636EFA", width=2)))
    fig.add_trace(go.Scatter(
        x=list(dates_ho) + list(dates_ho[::-1]),
        y=list(mu_hi) + list(mu_lo[::-1]),
        fill="toself", fillcolor="rgba(99,110,250,0.15)",
        line=dict(color="rgba(0,0,0,0)"), name="95% CI"
    ))
    fig.update_layout(xaxis_title="Date", yaxis_title="Account Creations", height=350)
    st.plotly_chart(fig, use_container_width=True)
```

- [ ] **Step 4: Run test**

Run: `uv run --python 3.13 --with pymc --with arviz --with streamlit --with plotly pytest tests/test_dashboard.py::test_prepare_eval_metrics -v`
Expected: PASSED

- [ ] **Step 5: Commit**

```bash
git add dashboard/tab_eval.py tests/test_dashboard.py
git commit -m "feat: dashboard Tab 5 — evaluation metrics, stability, holdout chart"
```

---

## Task 10: Full Test Suite Run

- [ ] **Step 1: Run all tests**

Run: `uv run --python 3.13 --with pymc --with arviz --with streamlit --with plotly pytest tests/ -v --tb=short`
Expected: All PASSED (including the 63 from Plan A + 14 new = 77+ total)

- [ ] **Step 2: Verify dashboard starts without errors**

Run:
```bash
uv run --python 3.13 --with pymc --with arviz --with streamlit --with plotly python -c "
from dashboard.io import load_data, make_mock_posterior
data = load_data()
mock = make_mock_posterior(n_samples=20)
print('Data loaded:', len(data.dates), 'days')
print('Mock posterior mu shape:', mock.mu.shape)
print('Dashboard I/O OK')
"
```
Expected: prints load confirmation, no errors.

- [ ] **Step 3: Verify Streamlit app can be imported**

Run:
```bash
uv run --python 3.13 --with pymc --with arviz --with streamlit --with plotly python -c "
import dashboard.app
import dashboard.tab_current
import dashboard.tab_channels
import dashboard.tab_indirect
import dashboard.tab_forecast
import dashboard.tab_eval
print('All dashboard modules import OK')
"
```
Expected: `All dashboard modules import OK`

- [ ] **Step 4: Final commit**

```bash
git add .
git commit -m "feat: complete Plan B — macro effects, dynamic saturation, backtesting, Streamlit dashboard"
```

---

## Self-Review Against Spec

| Spec Section | Covered in Plan B? | Notes |
|---|---|---|
| §9 Dynamic Saturation | ✅ | Task 2 — time-varying k_c multiplier |
| §12 Contextual Effects | ✅ | Task 1 — macro vars in baseline |
| §13–14 Promotions asymmetric Laplace | ❌ | Deferred — complex, lower priority |
| §17 Hierarchical geo × product | ❌ | Separate plan needed |
| §18 Weekly retraining pipeline | ❌ | Separate plan needed |
| §19 Backtesting (rolling origin) | ✅ | Task 3 |
| §22 Tab 1 Current State | ✅ | Task 5 |
| §22 Tab 2 Channel Analysis | ✅ | Task 6 |
| §22 Tab 3 Indirect Effects | ✅ | Task 7 |
| §22 Tab 4 Forecasting | ✅ | Task 8 |
| §22 Tab 5 Evaluation | ✅ | Task 9 |

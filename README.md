# Bayesian Marketing Mix Model (PyMC) — Consumer Fintech

A production-style **Bayesian Marketing Mix Model (MMM)** that estimates how much of a
fintech's **account creations** (and downstream **funded accounts**) each marketing
channel actually *caused* — separating paid impact from organic demand, quantifying
uncertainty throughout, and calibrating against incrementality experiments.

Built on PyMC, validated on a synthetic dataset with **known latent ground truth**, and
served through an interactive Streamlit dashboard.

**🔗 Live demo:** [**mmm-pymc.streamlit.app**](https://mmm-pymc.streamlit.app)  ·  built with [Streamlit Cloud](https://streamlit.io/cloud)

> The live demo runs on the **real trained posterior** (a thinned 100-draw copy committed for
> hosting; the full fit is 500 draws × 4 chains). See [Deploy your own](#deploy-your-own) below.

---

## What it answers

- **What is each channel's incremental ROI?** (not last-click attribution)
- **How much demand is organic** vs. driven by paid marketing?
- **Where should the next dollar go?** (marginal returns + saturation + a budget optimizer)
- **How do upper-funnel channels (TV, YouTube) drive lower-funnel spend** (Brand Search)?
- **What's the long-run value** once signups convert to funded accounts?
- **How much should we trust the model?** (holdout accuracy, calibration, week-over-week stability)

---

## Quickstart

```bash
make install          # uv sync — creates the venv with all dependencies

# 1. (Optional) regenerate the synthetic benchmark dataset
uv run python generate_dataset.py        # writes fintech_mmm_dataset_v1/

# 2. Train the model (writes inference_results.nc)
make train            # dev fit:  300 draws / 600 tune / 2 chains   (~25 min)
make train-full       # prod fit: 500 draws / 1500 tune / 4 chains  (~60–90 min)
make train-smoke      # tiny fit to verify the graph samples        (~2 min)

# 3. Launch the dashboard (auto-loads inference_results.nc, else demo mode)
make dashboard

# Tests
make test             # 118 tests
```

Requires Python ≥ 3.11 and [`uv`](https://docs.astral.sh/uv/). The NUTS sampler uses
`nutpie` (Rust); no extra setup needed.

---

## The model, in plain English

Marketing doesn't work like a spreadsheet. Three realities make naive attribution wrong,
and the model is built around each one:

1. **Diminishing returns (saturation).** The 10th million in TV spend buys fewer signups
   than the 1st. → **Hill saturation curve** per channel.
2. **Delayed, spread-out impact (carryover).** A TV burst keeps working for days. →
   **adstock** distributes each day's effect over following days.
3. **Indirect demand.** TV doesn't just create accounts directly — it makes people search
   our brand later, inflating "Brand Search" credit. → **generation → capture** structure.

On top of that, everything is **time-varying and uncertain**: channel effectiveness drifts
with seasons and creative fatigue, so every parameter is a *distribution*, not a point —
reported as **credible intervals** ("50% CI" = 50% probability the true value is in the band).

### The core equation

For daily national account creations `y_t`:

```
y_t  ~  NegativeBinomial( μ_t , α )

μ_t  =  baseline_t                                  ← organic demand (no marketing)
      + Σ_c  adstock_c[ scale_c · β_c,t · hill(spend_c,t , k_c) ]   ← direct effects
      + Σ_l  adstock_l[ β_l,t · hill(cap_spend_l,t + induced_l,t , k_l) ]  ← capture channels
      + promo_t                                     ← promotions / spikes
```

| Symbol | Meaning | Where |
|---|---|---|
| `baseline_t` | Organic demand floor, with trend + seasonal GP + macro effects | `model/baseline.py` |
| `β_c,t` | Time-varying ROI (effectiveness) of channel `c` | `model/gp.py` (locally-periodic GP) |
| `hill(·, k_c)` | Saturation: `spend / (spend + k_c)` | `model/saturation.py` |
| `scale_c` | Fixed scale mapping ROI×saturation into account-creation units | `model/priors.py` (`EFFECT_SCALE`) |
| `adstock[·]` | Carryover: NegBin-shaped weights applied to the *effect* | `model/transforms.py` (Toeplitz) |
| `induced_l,t` | Capture spend induced by upstream generation channels (`α_c,l`) | `model/indirect.py` |
| `promo_t` | Promotion lift with pull-forward / pull-back (asymmetric Laplace) | `model/promotions.py` |
| `α` | NegativeBinomial overdispersion | `model/mmm.py` |

### Key design choices

- **Bayesian / NUTS.** Full posterior via HMC; no point estimates treated as truth (Spec §2).
- **Locally-periodic GP** for time-varying parameters — a **non-centered GRW drift**
  ("today is like yesterday") **+ Fourier seasonal** ("today is like one year ago"),
  mean-zero projected. The non-centered + √T-normalized parameterization is what makes a
  ~10k-dimensional model actually converge (Spec §6).
- **Adstock wraps the saturated effect, not raw spend** — the carryover is applied to the
  channel's effect (after saturation), which matters when β is time-varying (Spec §8, §10).
- **β stays interpretable as ROI** (a fixed `EFFECT_SCALE` carries the magnitude), so
  experiment lift calibration and CPA priors remain on a comparable scale.
- **60-day burn-in** excluded from the likelihood so early-period carryover doesn't bias
  the fit (Spec §10).
- **Two-stage funnel** (account creation → funded account) via a log-normal survival
  delay (Spec §16).
- **Hierarchical geo × product** model with partial pooling available (`model/hierarchical.py`, Spec §17).
- **Experiment calibration**: each incrementality test injects a Gaussian constraint on the
  channel's ROI during its window (Spec §15).

---

## Project structure

```
data/loader.py          Load CSVs → national-daily (and geo×product) arrays, validate
model/
  transforms.py         NegBin adstock weights, FFT + Toeplitz application
  saturation.py         Hill saturation (numpy + pytensor)
  gp.py                 Non-centered locally-periodic GP, dynamic_parameter()
  baseline.py           Organic demand: trend + GP drift + macro effects
  direct.py             Direct channel effects (time-varying ROI × saturation × adstock)
  indirect.py           Demand generation → demand capture induced spend
  promotions.py         Additive + asymmetric-Laplace spikes, spike×channel interaction
  priors.py             CHANNEL_PRIORS, CPA_PRIORS, EFFECT_SCALE, ADSTOCK_PARAMS, prior predictive check
  mmm.py                Assembles the full Stage-1 model + likelihood
  multistage.py         Stage-2 funded-account survival model
  hierarchical.py       Geo × product partial-pooling model
  inference.py          NUTS runner (nutpie) + ROI extraction
calibration/experiments.py   Incrementality experiment → ROI calibration priors
evaluation/             crps.py · holdout.py · stability.py · backtest.py
optimization/           marginal_roi.py · budget.py (SLSQP allocator)
forecasting/engine.py   Scenario forecaster with posterior uncertainty
dashboard/              Streamlit app (io.py + 8 tab modules)
train.py                Train + save posterior          (make train)
run_stability.py        Expanding-window weekly refits   (week-over-week stability)
generate_dataset.py     Synthetic benchmark generator
tests/                  118 tests
docs/                   Original spec + dataset brief + implementation plans
```

---

## Dashboard

`make dashboard` opens 8 tabs (banner shows whether it's the **trained** posterior or a
demo mock). Every tab has plain-language intros and a glossary for non-technical readers.

1. **📊 Current State** — contribution waterfall, ROI table, predicted vs actual, and
   actionable callouts (where to grow / ease off, channel scorecard by next-dollar value).
2. **📈 Channel Analysis** — saturation curve, marginal ROI, time-varying ROI, adstock decay.
3. **🔗 Indirect Effects** — generation → capture α coefficients and a dollar decomposition
   of capture-channel spend (organic vs induced).
4. **🏦 Multi-Stage** — funnel KPIs, account-creations vs funded accounts, per-channel
   funding **survival curves**, channel × product funding heatmap.
5. **🗺️ Geography** — signups/spend by state, product mix, geo × channel spend heatmap.
6. **🧪 Lift Tests** — incrementality experiments: prior → experiment → model forest plot,
   per-experiment ROI timeline, uncertainty reduction & model/experiment agreement.
7. **🔮 Forecasting** — what-if spend planner (with explicit current-vs-planned $) and an
   "optimal reallocation" mode driven by the budget optimizer; incremental vs current.
8. **🎯 Evaluation** — CRPS, MAE, CI coverage, holdout fit, and **week-over-week stability**.

### Deploy your own

The dashboard is deployable to [Streamlit Community Cloud](https://share.streamlit.io) for free:

1. Push this repo to GitHub.
2. On Streamlit Cloud → **New app**, point it at:
   - **Repository:** your fork · **Branch:** `main`
   - **Main file path:** `dashboard/app.py`
   - **Python version:** 3.11+ (under *Advanced settings*)
3. Deploy. Dependencies install from `requirements.txt`.

**Data on the cloud.** The synthetic dataset (`fintech_mmm_dataset_v1/`) is committed, so the
app has its inputs. The full posterior (`inference_results.nc`, ~800 MB) is too large for
GitHub, so a **thinned copy** is committed instead:

```bash
# regenerate the deployable artifact after retraining (≈67 MB, 100 draws):
uv run python scripts/thin_posterior.py    # writes inference_results_dashboard.nc
```

The app loads `inference_results.nc` if present (your local full fit), otherwise falls back to
the committed `inference_results_dashboard.nc`, and finally to a demo mock if neither exists.

---

## Training results (production fit)

On the synthetic benchmark, the production fit (`make train-full`) **converges and
recovers the latent structure**:

| Diagnostic | Value | Target |
|---|---|---|
| Max R-hat | 1.04 | < 1.05 ✅ |
| Min ESS | 93 | > 50 ✅ |
| Divergences | 2 / 2000 | ~0 ✅ |
| Predicted vs actual (account creations) | MAPE 2.4%, corr 0.975 | — |
| Channel ROI **ranking** | recovered exactly (TV > YouTube > Meta > TikTok > Display) | — |

---

### Known limitations & caveats

- **Spike groups** — per-event multiplicative adjustments and the full
  Asymmetric-Laplace *mixture* are not implemented (single AL profile per group).
- **Hierarchical pooling** uses a Normal-deviation partial pooling rather than the
  spec's explicit `softmax(latent_weights)` cross-market form.
- **Weekly retraining** is demonstrated (clean-slate refits, expanding windows) but
  not wrapped in a scheduler/orchestration daemon.
- **Week-over-week stability** in the dashboard defaults to fast refits (noisy 50% band; the
  95% band is the reliable read). Rerun `run_stability.py --draws 500 --tune 1500 --chains 4`
  for production numbers.
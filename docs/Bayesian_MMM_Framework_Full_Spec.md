
# Bayesian Marketing Mix Modeling Framework (PyMC)
## Technical Design Specification (Expanded)

Version: 1.0

---

# 1. Purpose

This document defines the architecture for a production-grade Bayesian Marketing Mix Modeling (MMM) platform inspired by modern probabilistic approaches and Recast-style modeling.

The system must:

- Estimate incremental impact of marketing spend.
- Separate paid and organic demand.
- Model direct and indirect effects.
- Incorporate uncertainty throughout.
- Support hierarchical learning.
- Calibrate using incrementality experiments.
- Forecast future outcomes.
- Refresh weekly using a full Bayesian retraining workflow.

---

# 2. Modeling Philosophy

## Bayesian First

All parameters are distributions.

Inference is performed using:

- PyMC
- NUTS / Hamiltonian Monte Carlo
- Posterior sampling

No single-point estimates should be treated as truth.

### Uncertainty Reporting

Default:

- 50% Credible Interval

Optional:

- 80% Credible Interval
- 95% Credible Interval

Interpretation:

There is a 50% probability that the true value lies inside the reported interval.

---

# 3. Measurement Hierarchy

When evidence conflicts:

1. Incrementality Experiments
2. Holdout Forecast Performance
3. MMM Posterior Estimates
4. Platform Attribution

Experiments represent the strongest causal evidence.

MMM generalizes that evidence through time, geography, and channel interactions.

---

# 4. Business Discovery & Prior Elicitation

## Organic Demand

Questions:

- How much demand would exist without advertising?
- What percentage of sales are organic?

Examples:

- Challenger brand: 20–30%
- Growth brand: 30–60%
- Established brand: 70–80%+

Used to construct intercept priors.

---

## Purchase Journey

Questions:

- How long between impression and purchase?
- Is conversion immediate or delayed?

Examples:

- Food delivery: hours
- Apparel: days
- B2B SaaS: weeks
- Mattress: months

Used to construct carryover priors.

---

## Channel Roles

Examples:

Awareness:
- TV
- YouTube
- Podcast
- OOH

Consideration:
- Meta
- TikTok

Capture:
- Branded Search
- Affiliate

Used to build indirect effect structures.

---

## External Drivers

Potential controls:

- Holidays
- Promotions
- Pricing
- Macro economy
- Competitor activity
- Product launches
- Distribution changes
- iOS privacy changes

---

# 5. Prior Framework

## Step 1: Baseline Demand Priors

Estimate organic share of demand.

Baseline demand represents:

Revenue that would occur with zero marketing.

---

## Step 2: ROI / CPA Priors

Each channel receives informative priors.

Sources:

- Historical performance
- Experiments
- Benchmarks
- Stakeholder knowledge

---

## Step 3: Carryover Priors

Each channel receives:

- expected lag
- expected half-life
- expected carryover duration

---

## Step 4: Prior Predictive Checks

Before fitting:

1. Sample from priors.
2. Simulate outcomes.
3. Validate realism.

Reject priors producing impossible outcomes.

---

# 6. Mean-Zero Gaussian Processes

## Motivation

Standard GPs suffer from identifiability issues between:

- global level
- GP component

We therefore use Mean-Zero Gaussian Processes.

## Construction

Sample:

x ~ N(0, I)

subject to:

sum(x) = 0

Then:

GP_mz = Lx

where L is the covariance Cholesky factor.

This guarantees:

sum(GP_mz) = 0

---

## Dynamic Parameter Construction

z_t = (1-p)w + p * GP_mz,t

where:

- w = global level
- p = variability parameter

Transform:

theta_t =
lb + (ub-lb) * invlogit(z_t)

Used for:

- intercepts
- ROI
- saturation multipliers
- capture intercepts

---

# 7. Intercept Model

Represents baseline demand.

Formula:

intercept_t =
exp(
lb +
(ub-lb)
* invlogit(mean + trend*t + GP)
)

Purpose:

- organic demand
- macro trends
- business growth

---

# 8. Direct Marketing Effects

## Core Effect

effect_c,t =
beta_c,t *
hill(spend_c,t, k_c,t)

Components:

beta:
effectiveness

k:
saturation threshold

---

## Time-Varying Effectiveness

beta_c,t =
exp(
lb +
(ub-lb)
* invlogit(mean + trend*t + GP)
+ s_t
)

Allows:

- seasonality
- creative fatigue
- market shifts

---

# 9. Saturation

Assumption:

Marketing experiences diminishing returns.

Hill Function:

hill(spend,k)
= spend/(spend+k)

Interpretation:

Small k:
fast saturation

Large k:
slow saturation

---

## Dynamic Saturation

k_c,t =
saturation_c * multiplier_t

Multiplier:

exp(
lb +
(ub-lb)
* invlogit(mean + trend*t + GP)
+ s_t
)

Allows saturation to evolve through time.

---

# 10. Carryover & Time Shift

Marketing impact unfolds over time.

Example:

Spend = $100

Total impact = $200

Allocation:

Day 0 = 100
Day 1 = 50
Day 2 = 30
Day 3 = 20

---

## Negative Binomial Adstock

Reasons:

- support on non-negative integers
- sums to one
- flexible shapes

Can represent:

- immediate impact
- delayed peak
- long-tail decay

---

## Burn-In

Exclude first 60 days from likelihood.

Benefits:

- avoids edge effects
- reduces overfitting
- preserves carryover information

---

# 11. Demand Generation & Demand Capture

## Demand Generation

Spend controlled by advertiser.

Examples:

- TV
- Meta
- TikTok
- YouTube

## Demand Capture

Spend induced by demand.

Examples:

- Branded Search
- Affiliate
- Marketplace

---

## Induced Spend Model

spend_l,t =
intercept_l,t
+ sum(alpha_c,l * shifted_effect_c,l)

where:

alpha = influence coefficient

---

## Total Impact

Total Impact

= Direct Effect

+ Indirect Effect

Indirect effect propagates through capture channels.

---

# 12. Contextual Effects

Parameters may vary according to:

- weather
- inventory
- pricing
- economic indicators

Examples:

beta_t =
paid_context_t
* latent_beta_t

intercept_t =
base_context_t
* latent_intercept_t

---

# 13. Promotions & Spikes

Standard dummy variables are insufficient.

Need:

- pull-forward effects
- pull-back effects
- asymmetric behavior

---

## Spike Distribution

Use mixture of asymmetric Laplace distributions.

Parameters:

m = magnitude

sigma = skew

lambda = spread

Allows:

- positive spikes
- negative spikes
- mixed spikes

---

# 14. Spike Groups

Events recur.

Examples:

- Christmas
- Black Friday
- Prime Day

Each group receives:

group parameters

Each event receives:

event adjustments

parameter_event =
parameter_group
* adjustment_event

This enables borrowing statistical strength.

---

# 15. Incrementality Experiment Calibration

Experiments represent causal evidence.

Supported:

- Geo Holdouts
- Conversion Lift
- Brand Lift
- Synthetic Controls

---

## Required Inputs

- channel
- start date
- end date
- lift estimate
- standard error

---

## Calibration Objective

Without experiment:

ROI_t ~ Prior

With experiment:

ROI_t ~ Experiment Prior

Only during relevant periods.

---

## Experiment Prior Types

### Gaussian

ROI ~ N(mu, sigma)

### Strict Gaussian

Tighter concentration around estimate.

### Soft Uniform

Approximate uniform band around estimate.

---

## Calibration Modes

### Cumulative

Constraint applies over entire experiment window.

Preferred.

### Daily

Applies daily.

### Bookend

Applies only at start/end.

---

## Total Impact Calibration

Support:

Direct Only

or

Direct + Indirect

Direct + Indirect is preferred because it mirrors geo-lift measurement.

---

# 16. Multi-Stage MMM

Used when monetization occurs later.

Examples:

Account Creation -> Funded Account

Trial Signup -> Subscription

Lead -> Sale

---

## Stage 1

MMM predicts upstream conversion.

Output:

Incremental Stage 1 Conversions

---

## Stage 2

Fit survival model:

P(Final Conversion | Stage 1)

Condition on:

- channel
- signup date
- user features

---

## Final Value

LTV_c =
IncrementalStage1_c
*
ConversionRate_c
*
CustomerValue

Provides long-run incremental value.

---

# 17. Hierarchical Modeling

Supports:

- Geographies
- Product Lines
- Distribution Channels

---

## Latent Pooling

theta =
w_ind * individual
+ w_geo * geo_mean
+ w_channel * channel_mean

Weights:

softmax(latent_weights)

---

## Benefits

- stability
- partial pooling
- better estimates in sparse data

---

# 18. Weekly Retraining

Every week:

1. ingest new data
2. rebuild dataset
3. fit model from scratch
4. publish new posterior

No warm starts.

No reuse of previous posterior.

Clean-slate inference.

---

# 19. Model Evaluation

## Holdout Forecast Accuracy

Primary metric:

1 - scaled CRPS

Evaluate across previously published models.

---

## Stability Loops

Compare:

Week N

vs

Week N+1

Measure interval overlap.

Target:

75%–90%

---

## Backtesting

Rolling origin evaluation.

Assess:

- forecast accuracy
- ROI stability
- saturation stability

---

# 20. Forecasting Engine

Inputs:

- future spend
- budget changes
- scenarios

Outputs:

- revenue forecast
- conversions forecast
- ROI forecast
- uncertainty intervals

---

# 21. Budget Optimization

Must estimate:

Marginal ROI

at every spend level.

Optimization objective:

maximize incremental outcome

subject to:

budget constraints

---

# 22. Streamlit Dashboard

## Tab 1 — Current State

Waterfall:

Channel Contribution

Metrics:

- ROI
- Revenue Contribution
- Credible Intervals

---

## Tab 2 — Channel Analysis

Views:

- Saturation Curve
- Marginal ROI
- Time-Varying Effectiveness
- Carryover Curve

---

## Tab 3 — Indirect Effects

Show:

Generation → Capture relationships

Waterfall decomposition:

- baseline
- induced demand
- unexplained

---

## Tab 4 — Forecasting

Scenario Planning

Budget Allocation

Incremental Revenue Forecasts

---

## Tab 5 — Evaluation

Display:

- Holdout Accuracy
- CRPS
- Stability
- Backtests

---

# 23. Success Criteria

The system should:

1. Produce realistic prior predictive simulations.
2. Achieve strong out-of-sample performance.
3. Maintain stability between 75–90%.
4. Incorporate causal experiment evidence.
5. Estimate direct and indirect effects.
6. Produce calibrated uncertainty.
7. Support budget optimization.
8. Support forecasting.
9. Remain interpretable.

---

# References

https://getrecast.com/mmm-checklist/
https://docs.getrecast.com/docs/multi-stage-modeling
https://docs.getrecast.com/docs/how-recast-applies-incrementality-tests-to-the-mmm
https://docs.getrecast.com/docs/mean-zero-gaussian-processes-an-overview
https://getrecast.com/how-to-run-proper-backtests-and-holdout-forecast-checks-for-mmm/
https://getrecast.com/crps-evaluate-recast-models/

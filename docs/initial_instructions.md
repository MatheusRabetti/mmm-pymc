# Specs

* bayesian using pymc
  * Credible Interval (CI) that contains the middle 50% of our model’s estimates as the uncertainty interval.  we believe there is a 50% chance that the actual values lie within this range.
  * fitting happens via a Hamiltonian Monte Carlo (HMC) algorithm
* informative priors
  * Questions
    * How much of your business is organic?
      * This isn’t a fixed number — it’s a belief. For some DTC brands, it might be 20–30%. For legacy brands with strong word-of-mouth, it might be 70%+.
    * How long is your purchase journey?
      * Timing shapes incrementality. A mattress brand has a very different lag than a food delivery app. We use this to build realistic decay curves.
    * What role does each channel play?
      * We ask how teams think about channels — not just spend. Is YouTube driving awareness? Is paid search just picking up branded queries?
    * What else impacts performance?
      * We look for macro and micro factors — Black Friday spikes, pricing tests, iOS changes. These need to be modeled or explicitly excluded.
  * Step 1: Base Demand Estimation
    * Estimate the base level of demand, which is the portion of sales that occurs organically, independent of paid marketing. Established Brands: Older brands with strong recognition may have 70–80% while Challenger Brands: Newer brands often rely heavily on paid marketing, with only 20–30%.
  * Step 2: ROI and CPA Priors
    * These priors keep each channel’s estimate reasonable and consistent with overall business data.
  * Step 3: Timeshift Priors
    * Timeshift priors account for how long it takes for ad spend to translate into measurable results.
    * Each channel has its own shift curve
  * Step 4: Prior Predictive Checks
    * Before fitting the model to actual data, we validate the priors through simulations. This involves running the model using only the priors to make sure they produce plausible results.
    * If the simulations suggest implausible results—like predicting 10x more sales than the brand has ever achieved—we have to go back and adjust the priors.
* multi stage MMM -  conversions that happen at multiple stages - Account creation to account funded (e.g., fintech)
  * First, Recast estimates a “normal” MMM using the free-trial-signup endpoint as the KPI for the model
  * Then, Recast estimates a survival model that can not only predict the long-term conversion rate post trial signup, but also estimates how that conversion rate differs by marketing channel
* Preliminaries
  * time-varying covariates
    * uninformative priors for ROIs that change over time
    * time varying ROI instead of controling for seasonality
    * Incorporates two assumptions into a locally-periodic Gaussian Process prior: Today is like yesterday, Today is like one year ago, Today is more like one year ago than like two years ago ( Mean-Zero Gaussian Processes: An Overview -  Mean-Zero Gaussian Processes: An Overview.)
  * Intercept
    * lb and ub represent the upper and lower bounds for the intercept
    * mean and trend represent the latent linear trend in the intercept
    * GP is a locally-periodic Gaussian Process
  * ROIs — direct and indirect
    * Direct 
      * effect c,t = beta c,t  * hill(spend c,t; k c,t) 
      * The direct effect — before time-shifting (see below for how we estimate the time-shifting) — of marketing activity in a channel c at time t
      * this is how we model the “saturation” effect. The kappa term in there can be thought of as the amount that one can spend into that channel before the channel gets saturated. The beta term can be thought of as the efficiency of this saturated spend.
      * k c,t = saturation c * multiplier t
      * We model a saturation term for each channel, and a multiplier term for each time step. This multiplier term is the same mentioned above – it evolves according to a locally periodic Gaussian Process, which allows for the overall saturation level across a model to go up and down with the seasons and over time. The beta term is itself indexed by channel and time step — we model it with a locally periodic GP for each channel.
    * The time-varying multiplier
      * ```
            \mathrm{multiplier}
            =
            \exp\!\left[
            lb
            +
            (ub-lb)\,\operatorname{invlogit}\!\left(
            mean + trend\,t + GP
            \right)
            +
            s_t
            \right]
            $$
        ```
        * lb and ub represent the upper and lower bounds for the multiplier; mean and trend represent the latent linear trend in the multiplier; GP is a locally-periodic Gaussian Process; s(t) are saturation spikes, which represent rapid changes in the efficacy of a channel around a promotion or holiday
    * Indirect
      * 1. Channel Types and Indirect Effects

Recast distinguishes between two channel categories:

Demand Generation Channels: Spend is directly controlled by the advertiser (e.g., TV, Meta, YouTube).
Demand Capture Channels: Spend is largely driven by existing demand and cannot be fully controlled (e.g., branded search, affiliates).
Modeling Induced Demand Capture Spend

Spend in a demand capture channel is modeled as:

spend
l,t
	​

=intercept
l,t
	​

+
c∈demand generation
∑
	​

α
c,l
	​

⋅effect
c,l
shifted
	​


where:

intercept
l,t
	​

 = baseline spend level (modeled as a GP)
α
c,l
	​

 = strength of influence from generation channel c to capture channel l
effect
c,l
shifted
	​

 = lagged marketing effect from generation channel c

Implication: The total impact of a demand generation channel includes:

Its direct effect on the outcome.
Its indirect effect through induced spend in demand capture channels.

Both demand generation and demand capture channels contribute directly to business outcomes.

2. Core Outcome Model

The dependent variable (e.g., revenue, conversions) is modeled as:

depvar
t
	​

=intercept
t
	​

+spikes
t
	​

+
c=1
∑
N
	​

shift
c
	​

(β
c,t
	​

⋅hill
c
	​

(spend
c,t
	​

,k
c
	​

))

where:

t = time period
c = marketing channel
N = total number of channels (generation + capture)
hill(⋅) = saturation function
β
c,t
	​

 = channel effectiveness
shift(⋅) = adstock/time-distribution operator
spikes
t
	​

 = holidays, promotions, events
Contextual Effects

Key parameters can vary with external context:

intercept
t
	​

=(base context effect
t
	​

)⋅(latent intercept
t
	​

)
spikes
t
	​

=(base context effect
t
	​

)⋅(latent spikes
t
	​

)
β
c,t
	​

=(paid context effect
t
	​

)⋅(latent β
c,t
	​

)

This allows seasonality, macro factors, weather, pricing, etc. to influence baseline demand and channel effectiveness.

3. Saturation (Hill Function)
Assumption

Marketing channels experience diminishing returns:

Each additional dollar spent produces less incremental impact than the previous dollar.

Recast models this using a Hill (Monod) saturation function:

hill(spend
c,t
	​

,k
c
	​

)=
spend
c,t
	​

+k
c
	​

spend
c,t
	​

	​


where:

k
c
	​

 = channel-specific saturation parameter
Interpretation
Small k
c
	​

 → channel saturates quickly.
Large k
c
	​

 → channel remains efficient at higher spend levels.
Modeling Assumption

The model does not allow activation thresholds (i.e., channels suddenly becoming effective only after reaching a minimum spend level).

4. Time Shift (Adstock)
Assumption

Marketing effects occur over time rather than instantly.

Example:

Spend = $100
Estimated effect = $200

The model may allocate:

Day 0: $100
Day 1: $50
Day 2: $30
Day 3: $20

rather than attributing all $200 immediately.

Approach

Recast distributes effects using a Negative Binomial distribution.

Reasons:

Defined on non-negative integers (days after spend).
Weights sum to 1.
Flexible enough to model:
Fast-decaying effects
Delayed build-up effects
Long-tail impacts

The shift operator in the main equation applies this distribution to channel effects.

5. Spikes (Promotions, Holidays, Events)
Motivation

Events such as:

Christmas
Black Friday
Mother's Day
Promotional sales

can affect demand before, during, and after the event.

Unlike simple dummy variables, Recast allows:

Pull-forward effects
Pull-back effects
Interaction with marketing activity
Key Assumptions

Spike effects may be:

Positive
Negative
Mixed

The total effect of a promotion is not constrained to be positive.

6. Spike Parameterization

Spikes are modeled as a mixture of two Asymmetric Laplace distributions:

Y=Y
1
	​

+Y
2
	​


with density:

Y(x)=
σ+
σ
1
	​

λm
	​

{
exp(
σ
λx
	​

),
exp(−λxσ),
	​

x≤0
x>0
	​


Y(x)=
σ+
σ
1
	​

λm
	​

{
exp(
σ
λx
	​

),
exp(−λxσ),
	​

x≤0
x>0
	​


Parameters:

Parameter	Meaning
m	Magnitude
σ	Skewness
λ	Scale / spread

All parameters are constrained to be positive.

This allows flexible spike shapes with asymmetry before and after the event date.

7. Spike Groups

Many events repeat over time (e.g., Christmas).

To share information across recurring events:

Group Level

Each spike group has global parameters:

(m,σ,λ,…)
Event Level

Each individual occurrence receives multiplicative adjustments centered around 1.

Final event parameters are:

parameter
event
	​

=parameter
group
	​

×adjustment
event
	​

Benefit
Past Christmases inform future Christmas estimates.
Similar events borrow statistical strength from one another.
8. Time-Varying Parameters via Gaussian Processes

Several model parameters evolve through time.

For example, effectiveness is modeled as:

β
c,t
	​

=exp[lb+(ub−lb)⋅invlogit(mean+trend⋅t+GP)+s
t
	​

]

β
c,t
	​

=exp[lb+(ub−lb)⋅invlogit(mean+trend⋅t+GP)+s
t
	​

]

where:

GP = Gaussian Process
lb,ub = parameter bounds
s
t
	​

 = seasonal effects

This ensures effectiveness evolves smoothly over time while remaining within plausible limits.

9. Parameter Linking Across Markets and Models

Recast supports hierarchical information sharing.

Example:

tv
NY
	​

=w
ind
	​

⋅ind
NY
	​

+w
NY
	​

⋅mean
NY
	​

+w
TV
	​

⋅mean
TV
	​


where:

ind
NY
	​

 = market-specific deviation
mean
NY
	​

 = New York market average
mean
TV
	​

 = TV-channel average
w's are learned weights
Weight Estimation

Latent weights are sampled:

latent_weight
i
	​

∼Normal(strength
i
	​

,confidence
i
	​

)

Weights are then normalized:

weights=softmax(latent_weights)

Benefits:

Shares information across markets.
Shares information across channel types.
Allows partial pooling instead of forcing identical behavior.
Priors encode expected similarity while allowing the data to override them.


    
* fitting
  * out of sample fit (more concern with over fitting them under fitting)
  * Metric 1: Median Holdout Accuracy Median Holdout Accuracy – or Forecast Accuracy – is calculated as 1 minus the scaled Continuous Ranked Probability Score (CRPS) on the cumulative predictions and actuals over the forecast period. https://getrecast.com/crps-evaluate-recast-models/. Models fully refresh when they receive new data, which for most clients is 1x/week. This creates a “backlog” of previously published models whose predictive accuracy can be assessed. Holdout accuracy tests take each of these models published over the past 7 to ~90 days and ask: “If this model had been used to forecast recent performance, how close would its predictions have been to reality?”
* weekly update model - refit the entire MMM model each week, incorporating new data from the preceding week. 
* each run of the model knows nothing about previous runs. It’s a true “clean slate” run every time.
* model stability
  * assess how sensitive a model is to new data - Stability Loop
    * Stability Loops look at multiple models, each with 1 additional week of data and quantify how similar their estimates are.
    * stability is the amount of overlap between the uncertainty interval for last week’s model and the uncertainty interval for this week’s model.
    * stability goal between 75% and 90%.
* backtesting
  * https://getrecast.com/how-to-run-proper-backtests-and-holdout-forecast-checks-for-mmm/
* upper funnel spend (brand)
* hierarchical modeling - model different distribution channels across multiple product lines?
  * geo level 
* spikes feature - Did our latest promotion drive incremental revenue? Was it profitable? estimating their incremental pull-forward and pull-backwards effects.
* subchannels
* use results of lift tests for calibration (sharp model estimates but don't rely on them)
  * Take into account the time-bounded nature of experiments
  * Incorporate the uncertainty of experimental results
  * Incorporate evidence from multiple experiments
  * once lift tests are included the incrementality experiment result, you get priors that tighten the bounds for the time period
* channel saturation - Understand expected return at various levels of channel spend. See the impacts on your KPI of moving up and down diminishing returns curves.
* carryover
  * burn in - the way this is implemented is by excluding the first 60 days in the model from the Bayesian likelihood.
  * What that means is that although the model is able to see the spend and the revenue during this time period, the parameter estimates aren’t shaped by the fit during those first 60 days. However, conversions after those first 60 days are impacted by spend during the first 60 days, so it’s not like we’ve just moved the problem forward by 60 days.
  * burn-in period prevents the model from over-fitting to the conversions or revenue at the beginning of the time period that are influenced by things the model can’t observe.

# Outputs

A streamlit dashboard with multiple tabs

* Current state - paid search spend channels contribution (waterfall chart)
  * overall strategy - paid marketing ROI overtime (with uncertainity)
  * channels average average and marginal ROI (with uncertainity)
* Channel level tab 
  * channel saturation - budget vs incremental revenue
  * performance over time - incremental roi (marginal ROI)
  * time shift or adstock - number of days from spend vs percent of impact realized
* How upper funnel channels drive spend into lower funnel spend
  * lower funnel spend waterfall (search branded spend vs other channels (+ unexplainable and baseline))
* Forecast future sales based on input budget 
* Model evaluation
  * Backtesting

# Checklist

https://getrecast.com/mmm-checklist/

Claude Prompt

You are a senior data scientist and synthetic data generation expert.

Generate a realistic fintech Marketing Mix Modeling benchmark dataset that will be used to validate a Bayesian MMM framework implemented in PyMC.

The objective is NOT to create random data.

The objective is to create a realistic synthetic dataset with known latent structure that can be recovered by an advanced Bayesian MMM.

Output Requirements

Generate the following CSV files:

marketing_spend.csv
account_creations.csv
funded_accounts.csv

promotion_calendar.csv
experiment_registry.csv
macro_variables.csv

geo_dimension.csv
product_dimension.csv
channel_dimension.csv

Also generate:

truth/
├── true_roi.csv
├── true_saturation.csv
├── true_adstock.csv
├── true_indirect_effects.csv
├── true_baseline.csv
├── true_funding_rates.csv
Dataset Description

Industry:

Consumer Fintech

Primary KPI:

Funded Accounts

Intermediate KPI:

Account Creations

Marketing Funnel:

Marketing Spend
    ↓
Account Creation
    ↓
Funded Account

This is intentionally a 2-stage funnel.

Time Range

Generate:

2022-01-01
through
2024-12-31

Daily granularity.

Total:

1096 days
Geography Hierarchy

Generate:

United States

California
Texas
Florida
New York
Illinois

Each geography should have:

population_index
economic_index

stored in:

geo_dimension.csv

Schema:

geo_id
geo
population_index
economic_index
Product Hierarchy

Products:

Checking
Savings
Personal Loan
Credit Card

Hierarchy:

Banking
├── Checking
├── Savings

Credit
├── Personal Loan
└── Credit Card

Schema:

product_id
product
family
Marketing Channels

Demand Generation:

TV
YouTube
Meta Prospecting
TikTok
Display
Podcast

Demand Capture:

Brand Search
Affiliate
Marketplace

Schema:

channel
channel_type

where:

Demand Generation
Demand Capture
Marketing Spend Generation

Generate daily spend for:

date
geo
product
channel

Schema:

date
geo
product
channel
spend

Requirements:

Spend should include:

annual seasonality
weekly seasonality
random fluctuations
growth trend

Black Friday and Tax Season should increase spend.

TV should have largest spend.

Brand Search should be induced by upper-funnel channels.

Demand Generation → Demand Capture Structure

Create known indirect effects.

Ground truth:

TV → Brand Search
TV → Affiliate

YouTube → Brand Search
YouTube → Marketplace

Meta → Brand Search
Meta → Affiliate

TikTok → Brand Search

Generate actual capture spend as:

capture spend
=
baseline
+
weighted lagged generation effects
+
noise

Store actual coefficients in:

true_indirect_effects.csv

Schema:

generation_channel
capture_channel
alpha

Example:

TV -> Brand Search = 0.30
YouTube -> Brand Search = 0.20
Meta -> Affiliate = 0.15
Baseline Demand

Generate latent baseline demand.

Baseline should vary by:

geo
product
time

Use:

annual seasonality
trend
economic effects

Store true values in:

true_baseline.csv

Schema:

date
geo
product
baseline_demand
Channel ROI

Generate true time-varying ROI.

Each channel should have:

base ROI
trend
seasonality
GP-like drift

Example:

TV:
higher ROI in Q4

Meta:
creative fatigue cycles

Search:
relatively stable

Store:

date
channel
roi

in:

true_roi.csv
Saturation

Use Hill-style saturation.

Assign true saturation points:

TV: 250000

YouTube: 100000

Meta Prospecting: 50000

TikTok: 35000

Display: 30000

Podcast: 25000

Brand Search: 20000

Affiliate: 15000

Marketplace: 15000

Store:

channel
saturation_k

in:

true_saturation.csv
Adstock / Carryover

Generate known carryover curves.

Use Negative Binomial style carryover.

True peaks:

TV = 7 days

YouTube = 4 days

Meta = 2 days

TikTok = 1 day

Display = 1 day

Podcast = 5 days

Brand Search = 0

Affiliate = 0

Marketplace = 0

Store:

channel
peak_day
half_life

in:

true_adstock.csv
Account Creation Generation

Generate:

date
geo
product
account_creations

Account creations should be produced from:

baseline demand

+
direct channel effects

+
indirect effects

+
promotion effects

+
macro effects

+
noise

Use saturation and carryover.

This is the MMM target variable.

Funded Account Generation

Generate:

date
geo
product
funded_accounts

Funding should NOT be immediate.

Create channel-specific quality.

Example:

TV:
lower signup volume
higher funding quality

TikTok:
higher signup volume
lower funding quality

YouTube:
medium volume
high quality

Brand Search:
very high quality

Funding rates:

Checking:
45%

Savings:
50%

Personal Loan:
35%

Credit Card:
40%

Add channel-level adjustments.

Store truth in:

true_funding_rates.csv

Schema:

channel
product
funding_rate
median_days_to_fund

Funding should occur after a delay.

Use:

log-normal
or
Weibull

survival distributions.

Promotions

Generate:

promotion
start_date
end_date

Include:

Black Friday
Cyber Monday
Tax Season
Memorial Day
Back To School
Christmas

Promotions should affect:

spend
account creations
funded accounts
Macro Variables

Generate:

date
interest_rate
inflation
consumer_confidence
unemployment
competitor_spend_index

Requirements:

realistic ranges
smooth evolution
trend changes

Macro variables should influence baseline demand.

Incrementality Experiments

Generate:

experiment_id
channel
start_date
end_date
lift_estimate
standard_error
experiment_type

Create at least:

META_GEO_2023_05
YOUTUBE_HOLDOUT_2023_10
TV_GEO_2024_03

Example:

Meta:
ROI = 1.8
SE = 0.3

YouTube:
ROI = 2.5
SE = 0.5

TV:
ROI = 3.1
SE = 0.8

These should approximately match the true ROI curves during the experiment periods.

Data Quality Requirements

The dataset must satisfy:

No negative spend.
No negative account creations.
No negative funded accounts.
Funded accounts <= account creations.
Realistic seasonality.
Realistic promotions.
Recoverable MMM structure.
Known latent truth.
Daily granularity.
All CSVs must be generated.
Deliverable

Generate all CSV files and place them in:

fintech_mmm_dataset_v1/


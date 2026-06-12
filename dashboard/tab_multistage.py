"""
Tab 6: Multi-Stage Results

Shows the two-stage marketing funnel:
  Stage 1: Account Creations  (driven by marketing spend)
  Stage 2: Funded Accounts    (conversion with log-normal delay)

Displays:
- Funnel KPIs: overall conversion rate, avg days to fund
- Actual vs predicted funded accounts time series
- Funding rate by channel (from ground truth)
- Median days to fund by channel
- Channel quality ranking (funding rate × volume index)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from dashboard.io import MockPosterior
from data.loader import MMMData, ALL_CHANNELS


def _overall_conversion(funded_obs: np.ndarray, obs: np.ndarray) -> float:
    total_ac = obs.sum()
    return float(funded_obs.sum() / total_ac) if total_ac > 0 else 0.0


def prepare_funding_by_channel(funding_rate_df: pd.DataFrame) -> pd.DataFrame:
    """Average funding rate and median days per channel across products."""
    if funding_rate_df.empty:
        return pd.DataFrame(columns=["channel", "funding_rate", "median_days_to_fund"])
    return (
        funding_rate_df
        .groupby("channel", as_index=False)
        .agg(funding_rate=("funding_rate", "mean"),
             median_days_to_fund=("median_days_to_fund", "mean"))
        .sort_values("funding_rate", ascending=False)
        .reset_index(drop=True)
    )


def prepare_survival_curve(
    funding_rate_df: pd.DataFrame,
    channel: str,
    max_days: int = 90,
) -> pd.DataFrame:
    """
    Cumulative funding (survival) curve for one channel: of the accounts created
    today, what fraction have funded by day d?

    Modeled as: cum_funded(d) = funding_rate · LogNormal_CDF(d; median = median_days_to_fund).
    The curve rises to the channel's eventual funding_rate asymptote.
    """
    from scipy.stats import lognorm
    fr = prepare_funding_by_channel(funding_rate_df)
    row = fr[fr["channel"] == channel]
    if row.empty:
        return pd.DataFrame({"day": [], "pct_funded": []})
    rate = float(row["funding_rate"].iloc[0])
    median_days = float(row["median_days_to_fund"].iloc[0])
    days = np.arange(0, max_days + 1)
    # LogNormal with median = scale (exp(mu)); shape s controls spread
    cdf = lognorm.cdf(days, s=0.55, scale=max(median_days, 1.0))
    return pd.DataFrame({"day": days, "pct_funded": rate * cdf})


def prepare_funding_by_product(funding_rate_df: pd.DataFrame) -> pd.DataFrame:
    """Average funding rate per product across channels."""
    if funding_rate_df.empty:
        return pd.DataFrame(columns=["product", "funding_rate"])
    return (
        funding_rate_df
        .groupby("product", as_index=False)["funding_rate"]
        .mean()
        .sort_values("funding_rate", ascending=False)
        .reset_index(drop=True)
    )


def render_multistage(data: MMMData, posterior: MockPosterior) -> None:
    st.header("🏦 Multi-Stage Funnel — Account Creations → Funded Accounts")
    st.markdown(
        "A signup isn't worth much until the account is **funded**. This tab follows the "
        "money through the funnel: marketing drives **account creations** (Stage 1), and "
        "a share of those convert into **funded accounts** (Stage 2) — but not instantly, "
        "and not equally across channels. A channel that brings cheap signups that rarely "
        "fund can be worse than one with fewer, higher-quality signups."
    )

    burn_in = 60
    T_fit = len(posterior.obs)
    dates = data.dates[burn_in: burn_in + T_fit]

    # ── KPI cards ─────────────────────────────────────────────────────
    overall_cr = _overall_conversion(posterior.funded_obs, posterior.obs)
    avg_daily_ac = float(posterior.obs.mean())
    avg_daily_fa = float(posterior.funded_obs.mean())

    fr_df = prepare_funding_by_channel(posterior.funding_rate_df)
    avg_days = float(fr_df["median_days_to_fund"].mean()) if not fr_df.empty else 14.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall Conversion Rate", f"{overall_cr*100:.1f}%",
              help="funded accounts / account creations")
    c2.metric("Avg Daily Account Creations", f"{avg_daily_ac:,.0f}")
    c3.metric("Avg Daily Funded Accounts", f"{avg_daily_fa:,.0f}")
    c4.metric("Avg Median Days to Fund", f"{avg_days:.0f} days")

    st.divider()

    # ── Time series: AC vs Funded ──────────────────────────────────────
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.subheader("Account Creations vs Funded Accounts")

        smoothing = st.slider("Rolling average (days)", 1, 30, 7, key="ms_smooth")

        ac_smooth = pd.Series(posterior.obs).rolling(smoothing, center=True).mean()
        fa_smooth = pd.Series(posterior.funded_obs).rolling(smoothing, center=True).mean()
        mu_fa_mean = posterior.mu_funded.mean(axis=0)
        mu_fa_lo   = np.percentile(posterior.mu_funded, 25, axis=0)
        mu_fa_hi   = np.percentile(posterior.mu_funded, 75, axis=0)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=dates, y=ac_smooth, mode="lines",
                                  name="Account Creations", line=dict(color="#636EFA", width=2)))
        fig.add_trace(go.Scatter(x=dates, y=fa_smooth, mode="lines",
                                  name="Funded Accounts (actual)", line=dict(color="#00CC96", width=2)))
        fig.add_trace(go.Scatter(x=dates, y=mu_fa_mean, mode="lines",
                                  name="Funded (predicted mean)",
                                  line=dict(color="#FFA15A", width=1.5, dash="dash")))
        fig.add_trace(go.Scatter(
            x=list(dates) + list(dates[::-1]),
            y=list(mu_fa_hi) + list(mu_fa_lo[::-1]),
            fill="toself", fillcolor="rgba(255,161,90,0.15)",
            line=dict(color="rgba(0,0,0,0)"), name="50% CI (funded pred)"
        ))
        fig.update_layout(xaxis_title="Date", yaxis_title="Daily Count",
                          height=360, legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Funnel Breakdown")
        funnel_vals = [int(posterior.obs.sum()), int(posterior.funded_obs.sum())]
        fig2 = go.Figure(go.Funnel(
            y=["Account Creations", "Funded Accounts"],
            x=funnel_vals,
            textinfo="value+percent initial",
            marker=dict(color=["#636EFA", "#00CC96"]),
        ))
        fig2.update_layout(height=300, margin=dict(t=20, b=20))
        st.plotly_chart(fig2, use_container_width=True)

        st.caption(f"Period: {dates[0].date()} → {dates[-1].date()}")

    st.divider()

    # ── Funding rates by channel and product ──────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Funding Rate by Channel")
        if not fr_df.empty:
            fig3 = px.bar(
                fr_df, x="funding_rate", y="channel", orientation="h",
                color="funding_rate", color_continuous_scale="Teal",
                text=fr_df["funding_rate"].map(lambda x: f"{x*100:.1f}%"),
                title="Mean funding rate (avg across products)",
            )
            fig3.update_traces(textposition="outside")
            fig3.update_layout(height=380, coloraxis_showscale=False,
                               xaxis_tickformat=".0%")
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("Funding rate data not available.")

    with col_b:
        st.subheader("Median Days to Fund by Channel")
        if not fr_df.empty:
            fig4 = px.bar(
                fr_df.sort_values("median_days_to_fund"),
                x="median_days_to_fund", y="channel", orientation="h",
                color="median_days_to_fund", color_continuous_scale="Oranges_r",
                text=fr_df.sort_values("median_days_to_fund")["median_days_to_fund"]
                         .map(lambda x: f"{x:.0f}d"),
                title="Median days from signup to funded",
            )
            fig4.update_traces(textposition="outside")
            fig4.update_layout(height=380, coloraxis_showscale=False)
            st.plotly_chart(fig4, use_container_width=True)
        else:
            st.info("Days-to-fund data not available.")

    st.divider()

    # ── Survival / time-to-fund curves ─────────────────────────────────
    st.subheader("Funding Survival Curves — How Fast Do Signups Convert?")
    st.markdown(
        "For accounts created on a given day, this shows the **cumulative % funded** as "
        "days pass. The curve **levels off at the channel's eventual funding rate** (its "
        "quality ceiling), and **how quickly it climbs** reflects the time-to-fund. "
        "Steeper + higher = faster, better-quality conversion."
    )
    if not posterior.funding_rate_df.empty:
        default_sel = [c for c in ["TV", "TikTok", "Brand Search"] if c in ALL_CHANNELS]
        sel = st.multiselect("Channels to compare", ALL_CHANNELS, default=default_sel,
                             key="ms_survival_sel")
        max_days = st.slider("Days after signup", 30, 120, 90, step=10, key="ms_survival_days")
        fig_s = go.Figure()
        for ch in sel:
            curve = prepare_survival_curve(posterior.funding_rate_df, ch, max_days=max_days)
            if not curve.empty:
                fig_s.add_trace(go.Scatter(
                    x=curve["day"], y=curve["pct_funded"] * 100,
                    mode="lines", name=ch, line=dict(width=2),
                ))
        fig_s.update_layout(
            xaxis_title="Days since account creation",
            yaxis_title="% of signups funded (cumulative)",
            height=380, legend=dict(orientation="h", y=-0.25),
        )
        st.plotly_chart(fig_s, use_container_width=True)
        st.caption("Example read: a curve that plateaus at 55% means ~55% of that channel's "
                   "signups ever fund; where it reaches half its plateau is its median time-to-fund.")

    st.divider()

    # ── Channel quality heatmap ────────────────────────────────────────
    st.subheader("Funding Rate Heatmap — Channel × Product")
    if not posterior.funding_rate_df.empty:
        pivot = posterior.funding_rate_df.pivot(
            index="channel", columns="product", values="funding_rate"
        )
        # Reorder channels to match ALL_CHANNELS order
        ordered_ch = [ch for ch in ALL_CHANNELS if ch in pivot.index]
        pivot = pivot.loc[ordered_ch]

        fig5 = px.imshow(
            pivot,
            text_auto=".1%",
            color_continuous_scale="RdYlGn",
            aspect="auto",
            title="Funding rate by channel and product",
            zmin=0.2, zmax=0.8,
        )
        fig5.update_layout(height=400)
        st.plotly_chart(fig5, use_container_width=True)

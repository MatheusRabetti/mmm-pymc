"""Tab 1: Current State — waterfall, ROI table, predicted vs actual."""

from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from dashboard.io import MockPosterior
from data.loader import MMMData, ALL_CHANNELS


def prepare_actionable_insights(posterior: MockPosterior) -> dict:
    """
    Derive plain-language, decision-oriented signals from the posterior:
    - where the next dollar earns the most (highest marginal ROI, headroom left)
    - what's saturated (extra spend barely helps)
    - most/least efficient channels by ROI
    Returns a dict of summary values plus a per-channel DataFrame.
    """
    N = len(ALL_CHANNELS)
    beta = posterior.channel_beta.mean(axis=(0, 2))        # (N,) ROI
    k    = posterior.channel_k.mean(axis=0)                # (N,)
    scale = (np.asarray(posterior.channel_scale, dtype=float)
             if getattr(posterior, "channel_scale", None) is not None else np.ones(N))
    spend = (np.asarray(posterior.channel_spend_mean, dtype=float)
             if getattr(posterior, "channel_spend_mean", None) is not None
             else np.full(N, 50_000.0))

    saturation_pct = spend / (spend + k)                    # how far up the curve [0,1]
    marginal_roi = scale * beta * k / (spend + k) ** 2       # incremental signups per next $

    df = pd.DataFrame({
        "Channel": ALL_CHANNELS,
        "ROI": beta.round(2),
        "Current $/day": spend.round(0),
        "Saturation": (saturation_pct * 100).round(0),
        "Marginal signups per $1k": (marginal_roi * 1000).round(2),
    })

    invest = df.loc[df["Marginal signups per $1k"].idxmax(), "Channel"]
    # "Trim" = highest saturation among non-trivial spenders
    spenders = df[df["Current $/day"] > spend.max() * 0.05]
    trim = spenders.loc[spenders["Saturation"].idxmax(), "Channel"] if not spenders.empty else None
    best_roi = df.loc[df["ROI"].idxmax(), "Channel"]
    worst_roi = df.loc[df["ROI"].idxmin(), "Channel"]

    return {
        "table": df.sort_values("Marginal signups per $1k", ascending=False).reset_index(drop=True),
        "invest": invest, "trim": trim, "best_roi": best_roi, "worst_roi": worst_roi,
    }


def prepare_contribution_data(posterior: MockPosterior, n_days: int | None = None) -> pd.DataFrame:
    effect = posterior.channel_effect  # (S, 9, T_fit)
    if n_days is not None:
        effect = effect[:, :, -n_days:]
    mean_contrib = effect.mean(axis=(0, 2))  # (9,)
    baseline_mean = (posterior.baseline[:, -n_days:] if n_days else posterior.baseline).mean()
    channels_plus_base = ["Baseline"] + ALL_CHANNELS
    contribs = np.concatenate([[baseline_mean], mean_contrib])
    df = pd.DataFrame({"channel": channels_plus_base, "contribution": np.maximum(contribs, 0)})
    total = df["contribution"].sum()
    df["share_pct"] = (df["contribution"] / total * 100).round(1)
    return df.sort_values("contribution", ascending=False).reset_index(drop=True)


def prepare_roi_table(posterior: MockPosterior) -> pd.DataFrame:
    rows = []
    for c, ch in enumerate(ALL_CHANNELS):
        beta = posterior.channel_beta[:, c, :].mean(axis=1)
        p25, p50, p75 = np.percentile(beta, [25, 50, 75])
        rows.append({"Channel": ch, "ROI (median)": round(p50, 2),
                     "CI 25%": round(p25, 2), "CI 75%": round(p75, 2)})
    return pd.DataFrame(rows)


def render_current_state(data: MMMData, posterior: MockPosterior) -> None:
    st.header("📊 Current State — Where We Stand & What To Do")
    st.markdown(
        "The big picture: how many account creations marketing is driving, which channels "
        "deserve the credit, and **where to move the next dollar**. Organic ('baseline') "
        "demand is what we'd get with zero marketing — everything above it is paid impact."
    )

    # ── Actionable insights ───────────────────────────────────────────
    ins = prepare_actionable_insights(posterior)
    total_ac = float(posterior.obs.mean())
    paid_share = float(posterior.channel_effect.mean(axis=(0, 2)).sum() /
                       max(posterior.mu.mean(axis=0).mean(), 1e-6)) * 100

    k1, k2, k3 = st.columns(3)
    k1.metric("Avg account creations / day", f"{total_ac:,.0f}")
    k2.metric("Marketing-driven share", f"{paid_share:.0f}%",
              help="Share of account creations attributed to paid channels (rest is organic).")
    k3.metric("Most efficient channel (ROI)", ins["best_roi"])

    rec = f"📈 **Where to grow:** **{ins['invest']}** has the highest return on the *next* dollar — it still has headroom before saturating."
    if ins["trim"]:
        rec += f"  ✂️ **Where to ease off:** **{ins['trim']}** is the most saturated of our big spenders — extra budget there barely moves the needle."
    st.success(rec)

    with st.expander("📋 Channel scorecard — ROI, saturation & marginal return (ranked by next-dollar value)"):
        st.caption("**Saturation** = how far up the diminishing-returns curve a channel is "
                   "(high = little headroom). **Marginal signups per $1k** = account creations "
                   "the *next* $1,000 would add — the number to chase when allocating budget.")
        st.dataframe(ins["table"], use_container_width=True, hide_index=True)

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Channel Contribution Waterfall")
        st.caption("How average daily account creations split across organic baseline and each "
                   "paid channel, over the chosen window. Bigger bar = more signups attributed.")
        n_days = st.slider("Look-back window (days)", 30, 365, 90, step=30, key="cs_lookback")
        contrib_df = prepare_contribution_data(posterior, n_days=n_days)
        fig = px.bar(contrib_df, x="channel", y="contribution", color="channel",
                     text="share_pct", title=f"Last {n_days} days — posterior mean")
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        fig.update_layout(showlegend=False, xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("ROI Table (50% Credible Interval)")
        st.caption("Account creations per saturated $ of spend. The CI band shows our "
                   "confidence — a wide band means we're less sure about that channel.")
        st.dataframe(prepare_roi_table(posterior), use_container_width=True, hide_index=True)

    st.subheader("Predicted vs Actual Account Creations")
    st.caption("Model fit check: blue = model's prediction (with 50% band), black = what "
               "actually happened. Tight tracking means the model explains history well.")
    dates = data.dates[60:][:len(posterior.obs)]
    mu_mean = posterior.mu.mean(axis=0)
    mu_lo = np.percentile(posterior.mu, 25, axis=0)
    mu_hi = np.percentile(posterior.mu, 75, axis=0)
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=dates, y=posterior.obs, mode="lines",
                               name="Actual", line=dict(color="black", width=1.5)))
    fig2.add_trace(go.Scatter(x=dates, y=mu_mean, mode="lines",
                               name="Predicted", line=dict(color="#636EFA", width=2)))
    fig2.add_trace(go.Scatter(
        x=list(dates) + list(dates[::-1]),
        y=list(mu_hi) + list(mu_lo[::-1]),
        fill="toself", fillcolor="rgba(99,110,250,0.2)",
        line=dict(color="rgba(255,255,255,0)"), name="50% CI"
    ))
    fig2.update_layout(xaxis_title="Date", yaxis_title="Account Creations", height=350)
    st.plotly_chart(fig2, use_container_width=True)

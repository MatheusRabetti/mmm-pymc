"""Tab 1: Current State — waterfall, ROI table, predicted vs actual."""

from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from dashboard.io import MockPosterior
from data.loader import MMMData, ALL_CHANNELS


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
    st.header("Current State")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Channel Contribution Waterfall")
        n_days = st.slider("Look-back window (days)", 30, 365, 90, step=30, key="cs_lookback")
        contrib_df = prepare_contribution_data(posterior, n_days=n_days)
        fig = px.bar(contrib_df, x="channel", y="contribution", color="channel",
                     text="share_pct", title=f"Last {n_days} days — posterior mean")
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        fig.update_layout(showlegend=False, xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("ROI Table (50% Credible Interval)")
        st.dataframe(prepare_roi_table(posterior), use_container_width=True, hide_index=True)

    st.subheader("Predicted vs Actual Account Creations")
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

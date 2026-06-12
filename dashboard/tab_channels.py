"""Tab 2: Channel Analysis — saturation, marginal ROI, time-varying beta, adstock."""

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


def _scale_for(posterior: MockPosterior, c: int) -> float:
    """Per-channel effect scale (1.0 if absent, e.g. legacy posterior)."""
    if getattr(posterior, "channel_scale", None) is None:
        return 1.0
    return float(posterior.channel_scale[c])


def prepare_saturation_curve(posterior: MockPosterior, channel: str) -> pd.DataFrame:
    c = ALL_CHANNELS.index(channel)
    scale = _scale_for(posterior, c)
    k_samples = posterior.channel_k[:, c]
    k_mean = float(k_samples.mean())
    beta_mean = float(posterior.channel_beta[:, c, :].mean())
    spend_range = np.linspace(0, k_mean * 4, 200)
    # effect = scale · beta · hill(spend, k)  → account creations
    effect_mean = scale * beta_mean * spend_range / (spend_range + k_mean)
    effects_samples = np.array([scale * beta_mean * spend_range / (spend_range + k) for k in k_samples])
    return pd.DataFrame({
        "spend": spend_range,
        "effect_mean": effect_mean,
        "effect_lo": np.percentile(effects_samples, 25, axis=0),
        "effect_hi": np.percentile(effects_samples, 75, axis=0),
    })


def render_channel_analysis(data: MMMData, posterior: MockPosterior) -> None:
    st.header("📈 Channel Analysis — One Channel at a Time")
    st.markdown(
        "Pick a channel to see four things: how it **saturates** (diminishing returns as "
        "spend rises), the value of the **next dollar** (marginal ROI), how its "
        "**effectiveness drifts** over time, and how long its impact **carries over** after "
        "the spend (adstock)."
    )
    channel = st.selectbox("Select Channel", ALL_CHANNELS, key="ca_channel")
    dates_fit = data.dates[60:][:posterior.channel_beta.shape[2]]

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Saturation Curve")
        st.caption("Account creations vs daily spend. It bends because each extra dollar adds "
                   "fewer signups than the last — the flatter it gets, the more saturated.")
        sat_df = prepare_saturation_curve(posterior, channel)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sat_df["spend"], y=sat_df["effect_mean"],
                                  mode="lines", name="Mean", line=dict(color="#636EFA")))
        fig.add_trace(go.Scatter(
            x=list(sat_df["spend"]) + list(sat_df["spend"][::-1]),
            y=list(sat_df["effect_hi"]) + list(sat_df["effect_lo"][::-1]),
            fill="toself", fillcolor="rgba(99,110,250,0.2)",
            line=dict(color="rgba(0,0,0,0)"), name="50% CI"
        ))
        fig.update_layout(xaxis_title="Daily Spend ($)", yaxis_title="Creations", height=280)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Carryover (Adstock)")
        st.caption("Ad impact isn't instant: this shows what share of a day's effect lands on "
                   "day 0, day 1, day 2… Longer tails mean the channel keeps working for days.")
        p = ADSTOCK_PARAMS[channel]
        w = negbin_adstock_weights(p["peak_day"], p["half_life"], max_lag=60)
        fig3 = px.bar(pd.DataFrame({"lag": np.arange(len(w)), "weight": w}),
                      x="lag", y="weight", title=f"Adstock decay — {channel}")
        fig3.update_layout(height=240)
        st.plotly_chart(fig3, use_container_width=True)

    with col2:
        st.subheader("Marginal ROI")
        st.caption("Account creations the *next* dollar buys, at each spend level. Use it to "
                   "judge whether to add or pull budget — it falls as the channel saturates.")
        c_idx = ALL_CHANNELS.index(channel)
        scale = _scale_for(posterior, c_idx)
        k_mean = float(posterior.channel_k[:, c_idx].mean())
        beta_mean = float(posterior.channel_beta[:, c_idx, :].mean())
        spends = np.linspace(1, k_mean * 4, 200)
        # Marginal account creations per incremental $ = scale · d(beta·hill)/d(spend)
        mroi = scale * compute_marginal_roi(spends, k=k_mean, roi_mean=beta_mean)
        fig2 = px.line(pd.DataFrame({"spend": spends, "mroi": mroi}),
                       x="spend", y="mroi", title=f"Marginal account creations per $ — {channel}")
        fig2.update_layout(height=280)
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Time-Varying ROI (β)")
        st.caption("How the channel's effectiveness has drifted over time — e.g. seasonal "
                   "strength or creative fatigue. The band is our uncertainty.")
        beta = posterior.channel_beta[:, c_idx, :]
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(x=dates_fit, y=beta.mean(axis=0),
                                   mode="lines", name="Mean β", line=dict(color="#EF553B")))
        fig4.add_trace(go.Scatter(
            x=list(dates_fit) + list(dates_fit[::-1]),
            y=list(np.percentile(beta, 75, axis=0)) + list(np.percentile(beta, 25, axis=0)[::-1]),
            fill="toself", fillcolor="rgba(239,85,59,0.15)",
            line=dict(color="rgba(0,0,0,0)"), name="50% CI"
        ))
        fig4.update_layout(xaxis_title="Date", yaxis_title="β", height=240)
        st.plotly_chart(fig4, use_container_width=True)

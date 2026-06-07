"""Tab 5: Evaluation — CRPS, holdout chart, stability."""

from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from dashboard.io import MockPosterior
from data.loader import MMMData
from evaluation.holdout import HoldoutEvaluator
from evaluation.stability import compute_stability_report


def prepare_eval_summary(posterior: MockPosterior, holdout_days: int = 90) -> dict:
    T_fit = len(posterior.obs)
    holdout_start = max(0, T_fit - holdout_days)
    evaluator = HoldoutEvaluator(holdout_start=holdout_start)
    return evaluator.evaluate(posterior.obs, posterior.mu.T)


def render_evaluation(data: MMMData, posterior: MockPosterior) -> None:
    st.header("Model Evaluation")
    holdout_days = st.slider("Holdout window (days)", 30, 180, 90, step=30, key="ev_holdout")
    ev = prepare_eval_summary(posterior, holdout_days=holdout_days)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CRPS Score", f"{ev['crps_score']:.3f}")
    c2.metric("MAE", f"{ev['mae']:.0f}")
    c3.metric("50% CI Coverage", f"{ev['coverage_50']*100:.1f}%")
    c4.metric("95% CI Coverage", f"{ev['coverage_95']*100:.1f}%")

    st.divider()
    st.subheader("Stability (50% HDI Overlap, two random halves of posterior)")
    S = posterior.channel_beta.shape[0]
    half = S // 2
    ch_samples = {
        ch: (posterior.channel_beta[:half, c, :].mean(axis=1),
             posterior.channel_beta[half:, c, :].mean(axis=1))
        for c, ch in enumerate(posterior.channel_names)
    }
    stab = compute_stability_report(ch_samples)
    stab_df = pd.DataFrame([
        {"Channel": ch, "50% Overlap": f"{v['overlap_50']*100:.1f}%",
         "95% Overlap": f"{v['overlap_95']*100:.1f}%",
         "Stable": "✅" if v["stable"] else "⚠️"}
        for ch, v in stab.items()
    ])
    st.dataframe(stab_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Holdout: Predicted vs Actual")
    T_fit = len(posterior.obs)
    hs = max(0, T_fit - holdout_days)
    dates_ho = data.dates[60:][:T_fit][hs:]
    obs_ho = posterior.obs[hs:]
    mu_ho = posterior.mu[:, hs:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates_ho, y=obs_ho, mode="lines", name="Actual",
                              line=dict(color="black", width=1.5)))
    fig.add_trace(go.Scatter(x=dates_ho, y=mu_ho.mean(axis=0), mode="lines",
                              name="Forecast", line=dict(color="#636EFA", width=2)))
    fig.add_trace(go.Scatter(
        x=list(dates_ho) + list(dates_ho[::-1]),
        y=list(np.percentile(mu_ho, 97.5, axis=0)) + list(np.percentile(mu_ho, 2.5, axis=0)[::-1]),
        fill="toself", fillcolor="rgba(99,110,250,0.15)",
        line=dict(color="rgba(0,0,0,0)"), name="95% CI"
    ))
    fig.update_layout(xaxis_title="Date", yaxis_title="Account Creations", height=350)
    st.plotly_chart(fig, use_container_width=True)

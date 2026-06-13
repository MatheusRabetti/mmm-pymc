"""Tab 7: Evaluation — how much should we trust the model? CRPS, holdout, week-over-week stability."""

from __future__ import annotations
import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from dashboard.io import MockPosterior
from data.loader import MMMData
from evaluation.holdout import HoldoutEvaluator
from evaluation.stability import compute_interval_overlap, compute_stability_report

STABILITY_RUNS = "stability_runs.npz"


def prepare_eval_summary(posterior: MockPosterior, holdout_days: int = 90) -> dict:
    T_fit = len(posterior.obs)
    holdout_start = max(0, T_fit - holdout_days)
    evaluator = HoldoutEvaluator(holdout_start=holdout_start)
    return evaluator.evaluate(posterior.obs, posterior.mu.T)


def prepare_week_over_week_stability(path: str = STABILITY_RUNS) -> pd.DataFrame | None:
    """
    True week-over-week stability from expanding-window refits.

    Loads stability_runs.npz (channel → (n_weeks, S) time-averaged ROI samples) and
    computes the HDI interval overlap between each pair of CONSECUTIVE weekly models.
    Returns None if the runs file is absent.
    """
    if not os.path.exists(path):
        return None
    data = np.load(path, allow_pickle=True)
    weeks = list(data["weeks"])
    if len(weeks) < 2:
        return None

    rows = []
    for slug in data.files:
        if slug == "weeks":
            continue
        arr = data[slug]  # (n_weeks, S)
        channel = slug.replace("_", " ").title()
        overlaps_50, overlaps_95 = [], []
        for i in range(len(weeks) - 1):
            overlaps_50.append(compute_interval_overlap(arr[i], arr[i + 1], hdi_prob=0.5))
            overlaps_95.append(compute_interval_overlap(arr[i], arr[i + 1], hdi_prob=0.95))
        mean_50 = float(np.mean(overlaps_50))
        rows.append({
            "Channel": channel,
            "Avg 50% Overlap": f"{mean_50*100:.0f}%",
            "Avg 95% Overlap": f"{np.mean(overlaps_95)*100:.0f}%",
            "Status": "✅ stable" if 0.75 <= mean_50 <= 0.95 else
                      ("🔒 over-stable" if mean_50 > 0.95 else "⚠️ volatile"),
        })
    return pd.DataFrame(rows)


def render_evaluation(data: MMMData, posterior: MockPosterior) -> None:
    st.header("🎯 Model Evaluation — Can We Trust It?")
    st.markdown(
        "Before acting on the numbers, this tab checks the model against reality: "
        "**how accurately it forecasts**, whether its **uncertainty is honest**, and "
        "whether its estimates **stay stable** as new data arrives."
    )

    holdout_days = st.slider("Holdout window (days held out for the accuracy test)",
                             30, 180, 90, step=30, key="ev_holdout")
    ev = prepare_eval_summary(posterior, holdout_days=holdout_days)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Forecast Accuracy (CRPS)", f"{ev['crps_score']:.3f}",
              help="1 = perfect. Rewards being both accurate and well-calibrated. >0.8 is strong.")
    c2.metric("Avg Daily Error (MAE)", f"{ev['mae']:.0f}",
              help="Typical gap between predicted and actual account creations per day.")
    c3.metric("50% CI Coverage", f"{ev['coverage_50']*100:.0f}%",
              help="Of days where reality fell inside the 50% band. Ideal ≈ 50%.")
    c4.metric("95% CI Coverage", f"{ev['coverage_95']*100:.0f}%",
              help="Of days where reality fell inside the 95% band. Ideal ≈ 95%.")

    with st.expander("What do these mean?"):
        st.markdown(
            "- **CRPS** rolls accuracy + calibration into one score (1 = perfect). It's the "
            "primary health metric.\n"
            "- **Coverage** checks honesty: if the model says '50% chance', reality should land "
            "inside that band ~50% of the time. Much lower = overconfident; much higher = too vague.\n"
            "- **MAE** is the average miss in plain account-creation units."
        )

    st.divider()

    # ── Week-over-week stability ──────────────────────────────────────
    st.subheader("Week-over-Week Stability")
    wow = prepare_week_over_week_stability()
    if wow is not None:
        st.markdown(
            "Each week the model is **refit from scratch** on one more week of data. "
            "Stability measures how much each channel's ROI estimate **overlaps** with the "
            "previous week's — we want the model to update, not lurch. "
            "**Target: 75–90% overlap.** Too low = jumpy/unreliable; too high = barely learning."
        )
        st.dataframe(wow, width="stretch", hide_index=True)
        st.caption(
            "How to read it: channels in the 75–90% band update smoothly week to week. "
            "Channels below it move more — which can be **genuine** (channels with recent "
            "incrementality experiments or demand-capture channels whose induced spend shifts "
            "with upstream activity tend to drift more) or, if the refits used fast/reduced "
            "sampling, partly **MCMC noise** in the narrow 50% band (the wider 95% overlap is "
            "the more robust read in that case). Regenerate with "
            "`run_stability.py --draws 500 --tune 1500 --chains 4` for production-grade numbers."
        )
    else:
        st.info(
            "Week-over-week stability needs the expanding-window refits. "
            "Run `uv run python run_stability.py` to generate `stability_runs.npz`. "
            "Showing a single-model reproducibility proxy below instead."
        )
        st.caption("Proxy: HDI overlap between two random halves of the current posterior "
                   "(checks MCMC reproducibility, not week-over-week robustness).")
        S = posterior.channel_beta.shape[0]
        half = S // 2
        ch_samples = {
            ch: (posterior.channel_beta[:half, c, :].mean(axis=1),
                 posterior.channel_beta[half:, c, :].mean(axis=1))
            for c, ch in enumerate(posterior.channel_names)
        }
        stab = compute_stability_report(ch_samples)
        st.dataframe(pd.DataFrame([
            {"Channel": ch, "50% Overlap": f"{v['overlap_50']*100:.0f}%",
             "95% Overlap": f"{v['overlap_95']*100:.0f}%"}
            for ch, v in stab.items()
        ]), width="stretch", hide_index=True)

    st.divider()
    st.subheader("Holdout: Predicted vs Actual")
    st.caption("The model was scored on the most recent days. Black = what really happened; "
               "blue band = the model's predicted range. Good fit = black line stays inside the band.")
    T_fit = len(posterior.obs)
    hs = max(0, T_fit - holdout_days)
    dates_ho = data.dates[60:][:T_fit][hs:]
    obs_ho = posterior.obs[hs:]
    mu_ho = posterior.mu[:, hs:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates_ho, y=obs_ho, mode="lines", name="Actual",
                              line=dict(color="black", width=1.5)))
    fig.add_trace(go.Scatter(x=dates_ho, y=mu_ho.mean(axis=0), mode="lines",
                              name="Predicted", line=dict(color="#636EFA", width=2)))
    fig.add_trace(go.Scatter(
        x=list(dates_ho) + list(dates_ho[::-1]),
        y=list(np.percentile(mu_ho, 97.5, axis=0)) + list(np.percentile(mu_ho, 2.5, axis=0)[::-1]),
        fill="toself", fillcolor="rgba(99,110,250,0.15)",
        line=dict(color="rgba(0,0,0,0)"), name="95% CI"
    ))
    fig.update_layout(xaxis_title="Date", yaxis_title="Account Creations", height=350)
    st.plotly_chart(fig, width="stretch")

"""Tab 4: Forecasting & Budget Allocation."""

from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from dashboard.io import MockPosterior
from data.loader import MMMData, ALL_CHANNELS
from forecasting.engine import ScenarioForecaster
from optimization.budget import optimize_budget


def prepare_scenario_forecast(
    posterior: MockPosterior,
    horizon: int,
    per_channel_mult: dict[str, float] | None = None,
) -> dict:
    S = posterior.channel_beta.shape[0]
    N_CH = len(ALL_CHANNELS)

    # Representative current daily spend per channel.
    # Prefer the stored historical mean; fall back to inverting the saturation.
    if getattr(posterior, "channel_spend_mean", None) is not None:
        approx_spend = np.asarray(posterior.channel_spend_mean, dtype=float)
    else:
        k_mean = posterior.channel_k.mean(axis=0)
        beta_mean = posterior.channel_beta.mean(axis=(0, 2))
        effect_mean = posterior.channel_effect.mean(axis=(0, 2))
        denom = np.maximum(beta_mean - effect_mean, 1e-3)
        approx_spend = np.maximum(k_mean * effect_mean / denom, 1000)

    future_spend = np.tile(approx_spend, (horizon, 1)).astype(float)
    if per_channel_mult:
        for ch, mult in per_channel_mult.items():
            c = ALL_CHANNELS.index(ch)
            future_spend[:, c] *= mult

    # Scale beta into KPI units so the forecaster's beta·hill becomes scale·beta·hill
    scale = (np.asarray(posterior.channel_scale, dtype=float)
             if getattr(posterior, "channel_scale", None) is not None
             else np.ones(N_CH))

    T_fit = posterior.channel_beta.shape[2]
    beta_h = posterior.channel_beta[:, :, :min(horizon, T_fit)]
    if beta_h.shape[2] < horizon:
        pad = np.broadcast_to(posterior.channel_beta[:, :, -1:], (S, N_CH, horizon - beta_h.shape[2]))
        beta_h = np.concatenate([beta_h, pad], axis=2)
    beta_h = beta_h * scale[None, :, None]   # KPI-unit effective beta

    # Future baseline: hold the recent-mean organic level flat over the horizon
    bl_level = posterior.baseline[:, -30:].mean(axis=1, keepdims=True)  # (S, 1)
    bl_h = np.broadcast_to(bl_level, (S, horizon)).copy()

    forecaster = ScenarioForecaster(
        posterior_beta=beta_h,
        baseline_samples=bl_h,
        k_samples=posterior.channel_k,
    )
    r = forecaster.forecast(future_spend)
    return {"mean": r.mean, "hdi_50": r.hdi_50, "hdi_95": r.hdi_95,
            "total_mean": r.total_mean, "total_hdi_95": r.total_hdi_95}


def render_forecasting(data: MMMData, posterior: MockPosterior) -> None:
    st.header("🔮 Forecasting & Budget Allocation")
    st.markdown(
        "Plan ahead: change spend and see the predicted **account creations**, with an "
        "uncertainty band. Two ways to use it — try your own *what-if*, or let the model "
        "**recommend** where each dollar earns the most."
    )

    N_CH = len(ALL_CHANNELS)
    current_spend = (np.asarray(posterior.channel_spend_mean, dtype=float)
                     if getattr(posterior, "channel_spend_mean", None) is not None
                     else np.full(N_CH, 50_000.0))
    current_total = float(current_spend.sum())

    k_m = posterior.channel_k.mean(axis=0)
    b_m = posterior.channel_beta.mean(axis=(0, 2))
    scale = (np.asarray(posterior.channel_scale, dtype=float)
             if getattr(posterior, "channel_scale", None) is not None
             else np.ones(N_CH))
    eff_roi = (scale * b_m).tolist()  # KPI-unit return per saturated $

    horizon = st.slider("Forecast horizon (days)", 30, 180, 90, step=30, key="fc_horizon")

    # Baseline (keep current spend) forecast — the reference for "incremental"
    base_fc = prepare_scenario_forecast(posterior, horizon=horizon, per_channel_mult=None)
    base_total = base_fc["total_mean"]

    plan = st.radio(
        "Spend plan",
        ["Manual what-if", "Optimal reallocation (model's recommendation)"],
        horizontal=True, key="fc_plan",
        help="Manual: set a multiplier per channel (1.0 = keep today's spend). "
             "Optimal: the model redistributes a budget you choose to maximize account creations.",
    )

    if plan.startswith("Manual"):
        st.markdown("**Multiplier = how much of today's spend to run.** "
                    "`1.0` = keep current, `0.5` = half, `2.0` = double.")
        per_ch = {}
        cols = st.columns(3)
        for i, ch in enumerate(ALL_CHANNELS):
            with cols[i % 3]:
                per_ch[ch] = st.slider(
                    f"{ch}  (${current_spend[i]:,.0f}/day now)",
                    0.0, 3.0, 1.0, 0.1, key=f"fc_{ch}",
                )
        planned_spend = current_spend * np.array([per_ch[ch] for ch in ALL_CHANNELS])
    else:
        budget = st.number_input(
            "Total daily budget to allocate ($)",
            value=int(round(current_total, -3)), step=10_000, key="fc_budget",
            help=f"Defaults to today's total spend (${current_total:,.0f}/day) so you can see "
                 "the gain from reallocating the SAME budget.",
        )
        alloc = optimize_budget(float(budget), ALL_CHANNELS, k_m.tolist(), eff_roi)
        planned_spend = np.array([alloc[ch] for ch in ALL_CHANNELS])
        # Convert the recommended spend into the multiplier the forecaster expects
        per_ch = {ch: (planned_spend[i] / current_spend[i] if current_spend[i] > 0 else 0.0)
                  for i, ch in enumerate(ALL_CHANNELS)}

    # Forecast for the chosen plan
    result = prepare_scenario_forecast(posterior, horizon=horizon, per_channel_mult=per_ch)

    # ── Plan table: current vs planned spend ──────────────────────────
    plan_df = pd.DataFrame({
        "Channel": ALL_CHANNELS,
        "Current $/day": current_spend.round(0),
        "Planned $/day": planned_spend.round(0),
        "Change": [f"{(planned_spend[i]/current_spend[i]-1)*100:+.0f}%"
                   if current_spend[i] > 0 else "—" for i in range(N_CH)],
    })

    col1, col2 = st.columns([3, 2])
    with col1:
        days = np.arange(horizon)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=days, y=result["mean"], mode="lines",
                                  name="Planned", line=dict(color="#636EFA", width=2)))
        fig.add_trace(go.Scatter(
            x=list(days) + list(days[::-1]),
            y=list(result["hdi_50"][:, 1]) + list(result["hdi_50"][::-1, 0]),
            fill="toself", fillcolor="rgba(99,110,250,0.2)",
            line=dict(color="rgba(0,0,0,0)"), name="50% CI",
        ))
        fig.add_trace(go.Scatter(x=days, y=base_fc["mean"], mode="lines",
                                  name="Keep current spend",
                                  line=dict(color="gray", width=1.5, dash="dot")))
        fig.update_layout(xaxis_title="Days ahead", yaxis_title="Account Creations / day",
                          height=320, legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        planned_total = float(planned_spend.sum())
        incr = result["total_mean"] - base_total
        st.metric("Total account creations (horizon)", f"{int(result['total_mean']):,}",
                  delta=f"{int(incr):+,} vs keeping current spend")
        st.metric("Planned spend", f"${planned_total:,.0f}/day",
                  delta=f"${planned_total - current_total:+,.0f} vs current")
        if planned_total > 0:
            cpa = (planned_total * horizon) / max(result["total_mean"], 1)
            st.metric("Blended cost per signup", f"${cpa:,.0f}")
        st.caption("Dotted gray line = forecast if spend stays as-is. The gap is the "
                   "**incremental** impact of your plan.")

    st.dataframe(plan_df, use_container_width=True, hide_index=True)

    with st.expander("How the optimizer decides"):
        st.markdown(
            "It moves budget toward channels with the highest **marginal** return — the value "
            "of the *next* dollar — and away from channels that are already **saturated** "
            "(where extra spend barely moves the needle). It respects the total budget you set. "
            "The recommendation reflects the model's current ROI and saturation estimates, "
            "which carry uncertainty — treat it as a strong prior, not gospel."
        )

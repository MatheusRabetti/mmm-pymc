"""
Tab: Incrementality (Lift Tests) — how experiments shape the measurement.

Incrementality experiments (geo holdouts, conversion-lift) are the strongest causal
evidence we have for a channel's true ROI. The MMM uses each experiment as a
calibration constraint: during the experiment window it pulls that channel's ROI
toward the measured lift (± its standard error). This tab shows what experiments we
have, how the model's recovered ROI compares to them, and how much they tighten our
belief versus the prior.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from dashboard.io import MockPosterior
from data.loader import MMMData
from model.priors import CHANNEL_PRIORS


def prepare_experiment_table(experiments: pd.DataFrame) -> pd.DataFrame:
    """Readable experiment registry."""
    if experiments is None or experiments.empty:
        return pd.DataFrame()
    df = experiments.copy()
    df["start_date"] = pd.to_datetime(df["start_date"]).dt.date
    df["end_date"] = pd.to_datetime(df["end_date"]).dt.date
    df["lift ± SE"] = df.apply(lambda r: f"{r['lift_estimate']:.2f} ± {r['standard_error']:.2f}", axis=1)
    return df.rename(columns={
        "experiment_id": "Experiment", "channel": "Channel",
        "start_date": "Start", "end_date": "End", "experiment_type": "Type",
    })[["Experiment", "Channel", "Type", "Start", "End", "lift ± SE"]]


def prepare_calibration_comparison(
    posterior: MockPosterior,
    experiments: pd.DataFrame,
    fit_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    For each experiment, compare three things on the same ROI scale:
      - prior belief (CHANNEL_PRIORS lb..ub) — before any experiment
      - experiment estimate (lift ± SE) — the causal measurement
      - model posterior ROI during the experiment window (median, 50% CI)
    Plus the % uncertainty reduction (prior range → posterior 50% CI width).
    """
    rows = []
    for _, e in experiments.iterrows():
        ch = e["channel"]
        if ch not in posterior.channel_names:
            continue
        c = posterior.channel_names.index(ch)
        start = pd.to_datetime(e["start_date"])
        end = pd.to_datetime(e["end_date"])
        mask = (fit_dates >= start) & (fit_dates <= end)
        if not np.asarray(mask).any():
            continue
        beta_win = posterior.channel_beta[:, c, :][:, np.asarray(mask)].mean(axis=1)  # (S,)
        lo, med, hi = np.percentile(beta_win, [25, 50, 75])
        lift, se = float(e["lift_estimate"]), float(e["standard_error"])
        prior = CHANNEL_PRIORS.get(ch, {"roi_lb": np.nan, "roi_ub": np.nan})
        prior_w = prior["roi_ub"] - prior["roi_lb"]
        post_w = hi - lo
        # Agreement: does the model's 50% CI overlap the experiment's ±1 SE band?
        agree = not (hi < lift - se or lo > lift + se)
        rows.append({
            "experiment_id": e["experiment_id"], "channel": ch,
            "lift": lift, "se": se,
            "post_med": med, "post_lo": lo, "post_hi": hi,
            "prior_lb": prior["roi_lb"], "prior_ub": prior["roi_ub"],
            "uncertainty_reduction": (1 - post_w / prior_w) * 100 if prior_w > 0 else np.nan,
            "agree": agree,
        })
    return pd.DataFrame(rows)


def _forest_plot(comp: pd.DataFrame) -> go.Figure:
    """Prior range vs experiment estimate vs model posterior, one row per experiment."""
    fig = go.Figure()
    ys = comp["experiment_id"].tolist()

    # Prior range (faint horizontal line lb..ub)
    for _, r in comp.iterrows():
        fig.add_trace(go.Scatter(
            x=[r["prior_lb"], r["prior_ub"]], y=[r["experiment_id"]] * 2,
            mode="lines", line=dict(color="rgba(150,150,150,0.5)", width=10),
            showlegend=False, hovertemplate="prior range %{x:.2f}<extra></extra>",
        ))
    # Legend proxy for prior
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines",
                             line=dict(color="rgba(150,150,150,0.5)", width=10),
                             name="Prior range (before experiment)"))

    # Experiment estimate ± SE (gold)
    fig.add_trace(go.Scatter(
        x=comp["lift"], y=ys, mode="markers", name="Experiment (lift ± SE)",
        marker=dict(color="#FFA15A", size=12, symbol="diamond"),
        error_x=dict(type="data", array=comp["se"], color="#FFA15A", thickness=2),
        hovertemplate="experiment %{x:.2f}<extra></extra>",
    ))
    # Model posterior in-window (blue, 50% CI)
    fig.add_trace(go.Scatter(
        x=comp["post_med"], y=ys, mode="markers", name="Model ROI in window (50% CI)",
        marker=dict(color="#636EFA", size=11),
        error_x=dict(type="data", symmetric=False,
                     array=comp["post_hi"] - comp["post_med"],
                     arrayminus=comp["post_med"] - comp["post_lo"],
                     color="#636EFA", thickness=2),
        hovertemplate="model %{x:.2f}<extra></extra>",
    ))
    fig.update_layout(
        xaxis_title="ROI (account creations per saturated $)",
        height=120 + 70 * len(comp), legend=dict(orientation="h", y=-0.3),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    return fig


def _timeline_plot(posterior, comp_row, fit_dates) -> go.Figure:
    """Channel's time-varying ROI with the experiment window shaded + lift band."""
    ch = comp_row["channel"]
    c = posterior.channel_names.index(ch)
    beta = posterior.channel_beta[:, c, :]  # (S, T)
    mean = beta.mean(axis=0)
    lo = np.percentile(beta, 25, axis=0)
    hi = np.percentile(beta, 75, axis=0)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fit_dates, y=mean, mode="lines",
                             name="Model ROI", line=dict(color="#636EFA", width=2)))
    fig.add_trace(go.Scatter(
        x=list(fit_dates) + list(fit_dates[::-1]),
        y=list(hi) + list(lo[::-1]),
        fill="toself", fillcolor="rgba(99,110,250,0.15)",
        line=dict(color="rgba(0,0,0,0)"), name="50% CI",
    ))
    return fig


def render_lift_tests(data: MMMData, posterior: MockPosterior) -> None:
    st.header("🧪 Incrementality (Lift Tests) — The Measurement Anchor")
    st.markdown(
        "**Lift tests are the gold standard.** A geo holdout or conversion-lift experiment "
        "measures a channel's *causal* ROI directly — what genuinely wouldn't have happened "
        "without the spend. The MMM treats these as the strongest evidence: during each "
        "experiment's window it **pulls that channel's ROI toward the measured lift** (within "
        "the experiment's uncertainty). This tab shows what we tested and how it shaped the model."
    )

    experiments = data.experiments
    if experiments is None or experiments.empty:
        st.info("No incrementality experiments registered.")
        return

    fit_dates = data.dates[60:][:posterior.channel_beta.shape[2]]
    comp = prepare_calibration_comparison(posterior, experiments, fit_dates)

    # ── KPIs ──────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    c1.metric("Experiments calibrating the model", f"{len(comp)}")
    if not comp.empty:
        c2.metric("Avg uncertainty reduction", f"{comp['uncertainty_reduction'].mean():.0f}%",
                  help="How much narrower the model's in-window ROI is vs the prior range.")
        n_agree = int(comp["agree"].sum())
        c3.metric("Model agrees with experiment", f"{n_agree}/{len(comp)}",
                  help="Model's 50% CI overlaps the experiment's lift ± SE band.")

    st.divider()
    st.subheader("Experiment Registry")
    st.caption("The causal experiments fed into the model as calibration constraints.")
    st.dataframe(prepare_experiment_table(experiments), width="stretch", hide_index=True)

    if comp.empty:
        return

    st.divider()
    st.subheader("Prior → Experiment → Model")
    st.markdown(
        "Each row is one experiment. **Gray bar** = what we believed before (prior range). "
        "**Gold diamond** = the experiment's measured lift (± its standard error). "
        "**Blue dot** = the model's recovered ROI during that window (50% credible interval). "
        "When the blue dot sits near the gold diamond and is much narrower than the gray bar, "
        "the experiment has successfully sharpened the measurement."
    )
    st.plotly_chart(_forest_plot(comp), width="stretch")

    st.divider()
    st.subheader("How an Experiment Anchors a Channel Over Time")
    sel = st.selectbox("Experiment", comp["experiment_id"].tolist(), key="lift_sel")
    row = comp[comp["experiment_id"] == sel].iloc[0]
    start = pd.to_datetime(experiments.set_index("experiment_id").loc[sel, "start_date"])
    end = pd.to_datetime(experiments.set_index("experiment_id").loc[sel, "end_date"])

    fig = _timeline_plot(posterior, row, fit_dates)
    # Shade the experiment window
    fig.add_vrect(x0=start, x1=end, fillcolor="rgba(255,161,90,0.25)", line_width=0,
                  annotation_text="experiment window", annotation_position="top left")
    # Experiment lift ± SE as a horizontal band across the window
    fig.add_hrect(y0=row["lift"] - row["se"], y1=row["lift"] + row["se"],
                  x0=start, x1=end, fillcolor="rgba(255,161,90,0.0)", line_width=0)
    fig.add_trace(go.Scatter(
        x=[start, end], y=[row["lift"], row["lift"]], mode="lines",
        name="Experiment lift", line=dict(color="#FFA15A", width=3, dash="dash"),
    ))
    fig.update_layout(xaxis_title="Date", yaxis_title=f"{row['channel']} ROI",
                      height=360, legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")

    verdict = ("✅ The model's ROI during the window agrees with the experiment — the two "
               "independent methods corroborate each other."
               if row["agree"] else
               "⚠️ The model's in-window ROI sits outside the experiment's ± SE band. The "
               "calibration nudges them together, but a gap can flag scale/timing differences "
               "worth investigating.")
    (st.success if row["agree"] else st.warning)(verdict)

    with st.expander("Why measure incrementality at all?"):
        st.markdown(
            "- **Attribution lies.** Last-click and platform-reported conversions over-credit "
            "channels that simply intercept existing demand (e.g. branded search).\n"
            "- **Experiments are causal.** A geo holdout withholds spend in matched regions and "
            "measures the real difference — the closest thing to ground truth.\n"
            "- **But experiments are expensive and time-bounded.** The MMM generalizes a few "
            "sharp experiments across all time, channels and geographies — anchored where we "
            "have causal evidence, modeled everywhere else.\n\n"
            "*Note:* showing the full counterfactual (model **with** vs **without** this "
            "experiment) requires a second fit with calibration disabled — available on request."
        )

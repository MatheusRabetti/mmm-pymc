"""Tab 3: Indirect Effects — gen→cap alpha coefficients and waterfall."""

from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from dashboard.io import MockPosterior
from data.loader import MMMData, CAP_CHANNELS


def prepare_indirect_waterfall(posterior: MockPosterior) -> pd.DataFrame:
    rows = []
    for link, alpha in posterior.indirect_alpha.items():
        parts = link.split(" → ")
        rows.append({"link": link, "generation_channel": parts[0],
                     "capture_channel": parts[1], "alpha": round(float(alpha), 3)})
    return pd.DataFrame(rows)


def render_indirect_effects(data: MMMData, posterior: MockPosterior) -> None:
    st.header("🔗 Indirect Effects — Generation → Capture")
    st.markdown(
        "Upper-funnel channels (TV, YouTube, Meta…) don't only create accounts directly — "
        "they also **generate demand that surfaces later** in capture channels like Brand "
        "Search. Judge Brand Search alone and we'd over-credit it while under-crediting the "
        "channels that sparked the interest. The **α** values show how strongly each "
        "generation channel feeds each capture channel."
    )
    indirect_df = prepare_indirect_waterfall(posterior)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Alpha Coefficients")
        fig = px.bar(indirect_df.sort_values("alpha"),
                     x="alpha", y="link", orientation="h", color="generation_channel",
                     title="Gen → Cap influence (α)")
        fig.update_layout(height=380, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Capture Channel Decomposition")
        cap_rows = []
        for cap_ch in CAP_CHANNELS:
            links = indirect_df[indirect_df["capture_channel"] == cap_ch]
            induced = links["alpha"].sum() * 100
            cap_rows.append({"cap": cap_ch, "component": "Baseline", "pct": max(0, 100 - induced)})
            for _, r in links.iterrows():
                cap_rows.append({"cap": cap_ch, "component": f"← {r['generation_channel']}",
                                  "pct": r["alpha"] * 100})
        cap_df = pd.DataFrame(cap_rows)
        fig2 = px.bar(cap_df, x="cap", y="pct", color="component", barmode="stack",
                      title="Capture channel spend decomposition (%)")
        fig2.update_layout(height=380)
        st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(indirect_df[["generation_channel", "capture_channel", "alpha"]],
                 use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Capture Channel Dollar Decomposition")
    st.caption("Average daily capture-channel spend split into organic demand vs. spend induced by generation channels.")
    cap_ch_sel = st.selectbox("Capture channel", CAP_CHANNELS, key="ie_cap_dollar")
    wf_df = prepare_dollar_waterfall(posterior, data, capture_channel=cap_ch_sel)
    fig_wf = px.bar(
        wf_df, x="component", y="daily_spend_usd", color="component",
        title=f"{cap_ch_sel} — avg daily spend decomposition ($)",
        labels={"daily_spend_usd": "Daily Spend ($)", "component": ""},
    )
    fig_wf.update_layout(showlegend=False, height=320)
    st.plotly_chart(fig_wf, use_container_width=True)


def prepare_dollar_waterfall(
    posterior: MockPosterior,
    data: MMMData,
    capture_channel: str = "Brand Search",
    burn_in: int = 60,
) -> pd.DataFrame:
    """
    Decompose a capture channel's avg daily spend into:
    - Organic Baseline (spend unexplained by generation channels)
    - Induced contribution per generation channel (alpha × avg adstocked gen spend)
    - Unexplained residual (if any)

    Returns DataFrame with columns: component, daily_spend_usd
    """
    from data.loader import GEN_CHANNELS, ALL_CHANNELS
    from model.transforms import adstock_all_channels
    from model.priors import ADSTOCK_PARAMS

    cap_col = ALL_CHANNELS.index(capture_channel)
    actual_cap_spend = float(data.spend.values[burn_in:, cap_col].mean())  # $/day

    gen_spend_nat = data.spend.values[burn_in:, [ALL_CHANNELS.index(ch) for ch in GEN_CHANNELS]]
    gen_adstocked = adstock_all_channels(
        gen_spend_nat,
        peak_days=[ADSTOCK_PARAMS[ch]["peak_day"] for ch in GEN_CHANNELS],
        half_lives=[ADSTOCK_PARAMS[ch]["half_life"] for ch in GEN_CHANNELS],
    )

    rows = [{"component": "Organic Baseline", "daily_spend_usd": 0.0}]
    total_induced = 0.0
    for link, alpha in posterior.indirect_alpha.items():
        if f"→ {capture_channel}" not in link:
            continue
        gen_ch = link.split(" → ")[0]
        if gen_ch not in GEN_CHANNELS:
            continue
        g_idx = GEN_CHANNELS.index(gen_ch)
        avg_gen_ads = float(gen_adstocked[:, g_idx].mean())
        induced_dollars = float(alpha) * avg_gen_ads
        total_induced += induced_dollars
        rows.append({"component": f"← {gen_ch}", "daily_spend_usd": induced_dollars})

    baseline_dollars = max(0.0, actual_cap_spend - total_induced)
    rows[0]["daily_spend_usd"] = baseline_dollars

    residual = actual_cap_spend - baseline_dollars - total_induced
    if abs(residual) > 1:
        rows.append({"component": "Unexplained", "daily_spend_usd": max(0.0, residual)})

    return pd.DataFrame(rows)

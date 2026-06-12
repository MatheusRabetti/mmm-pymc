"""
Tab 7: Geo-Level Results

Shows geographic breakdowns using the hierarchical dataset:
- Account creations by geography over time
- Marketing spend allocation by geography
- Key metrics table per geo
- Product mix within each geography
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from dashboard.io import MockPosterior
from data.loader import MMMData, GEOS, PRODUCTS, ALL_CHANNELS


_GEO_COLORS = {
    "California":  "#636EFA",
    "Texas":       "#EF553B",
    "Florida":     "#00CC96",
    "New York":    "#AB63FA",
    "Illinois":    "#FFA15A",
}

_PRODUCT_COLORS = {
    "Checking":      "#636EFA",
    "Savings":       "#00CC96",
    "Personal Loan": "#EF553B",
    "Credit Card":   "#FFA15A",
}


@st.cache_data(show_spinner="Loading geo-level data…")
def _load_hier():
    from data.loader import load_hierarchical_data
    return load_hierarchical_data(burn_in=60)


def prepare_ac_by_geo(ac_gp: np.ndarray, dates) -> pd.DataFrame:
    """Sum account creations over products → (T_fit, G) then melt."""
    ac_geo = ac_gp.sum(axis=2)  # (T_fit, G)
    rows = []
    for g_idx, geo in enumerate(GEOS):
        for t, d in enumerate(dates):
            rows.append({"date": d, "geo": geo, "account_creations": ac_geo[t, g_idx]})
    return pd.DataFrame(rows)


def prepare_spend_by_geo(spend_gp: np.ndarray) -> pd.DataFrame:
    """Total spend per geo (summed over T, P, C)."""
    total = spend_gp.sum(axis=(0, 2, 3))  # (G,)
    return pd.DataFrame({"geo": GEOS, "total_spend": total})


def prepare_metrics_table(ac_gp: np.ndarray, spend_gp: np.ndarray) -> pd.DataFrame:
    """Per-geo summary: total AC, total spend, cost per AC."""
    rows = []
    for g_idx, geo in enumerate(GEOS):
        ac   = float(ac_gp[:, g_idx, :].sum())
        sp   = float(spend_gp[:, g_idx, :, :].sum())
        rows.append({
            "Geography": geo,
            "Total Signups": f"{int(ac):,}",
            "Total Spend ($)": f"${sp:,.0f}",
            "Cost per Signup ($)": f"${sp/ac:.2f}" if ac > 0 else "—",
            "Daily Avg Signups": f"{ac/ac_gp.shape[0]:.0f}",
        })
    return pd.DataFrame(rows)


def render_geo_analysis(data: MMMData, posterior: MockPosterior) -> None:
    st.header("🗺️ Geographic Results")
    st.markdown(
        "Where our signups and spend come from, and how the product mix differs by state. "
        "Use it to spot regions that are over- or under-invested relative to the demand "
        "they generate."
    )

    hier = _load_hier()
    T_fit = hier.ac_gp.shape[0]
    dates = hier.dates

    # ── KPI cards ─────────────────────────────────────────────────────
    ac_by_geo_total = hier.ac_gp.sum(axis=(0, 2))  # (G,)
    top_geo = GEOS[int(np.argmax(ac_by_geo_total))]
    total_ac = int(ac_by_geo_total.sum())
    top_share = float(ac_by_geo_total.max() / ac_by_geo_total.sum()) * 100

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Account Creations (all geos)", f"{total_ac:,}")
    c2.metric("Top Geography", top_geo)
    c3.metric(f"{top_geo} Share", f"{top_share:.1f}%")

    st.divider()

    # ── Account creations over time by geo ────────────────────────────
    st.subheader("Account Creations by Geography")
    view_type = st.radio("Chart type", ["Lines", "Stacked Area"], horizontal=True, key="geo_chart_type")
    smoothing = st.slider("Rolling average (days)", 1, 30, 14, key="geo_smooth")

    ac_df = prepare_ac_by_geo(hier.ac_gp, dates)
    ac_df["ac_smooth"] = (
        ac_df.groupby("geo")["account_creations"]
        .transform(lambda s: s.rolling(smoothing, center=True, min_periods=1).mean())
    )

    if view_type == "Lines":
        fig = px.line(
            ac_df, x="date", y="ac_smooth", color="geo",
            color_discrete_map=_GEO_COLORS,
            labels={"ac_smooth": f"{smoothing}-day avg AC", "date": "Date", "geo": "Geography"},
        )
    else:
        fig = px.area(
            ac_df, x="date", y="ac_smooth", color="geo",
            color_discrete_map=_GEO_COLORS,
            labels={"ac_smooth": f"{smoothing}-day avg AC", "date": "Date", "geo": "Geography"},
        )
    fig.update_layout(height=360, legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ── Spend and contribution breakdown ──────────────────────────────
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Total Spend by Geography")
        sp_df = prepare_spend_by_geo(hier.spend_gp)
        fig2 = px.pie(sp_df, values="total_spend", names="geo",
                      color="geo", color_discrete_map=_GEO_COLORS,
                      title="Spend share by geography")
        fig2.update_layout(height=320)
        st.plotly_chart(fig2, use_container_width=True)

    with col_right:
        st.subheader("Account Creation Share by Geography")
        ac_totals = {geo: float(hier.ac_gp[:, g, :].sum()) for g, geo in enumerate(GEOS)}
        ac_share_df = pd.DataFrame(list(ac_totals.items()), columns=["geo", "total_ac"])
        fig3 = px.pie(ac_share_df, values="total_ac", names="geo",
                      color="geo", color_discrete_map=_GEO_COLORS,
                      title="Account creation share by geography")
        fig3.update_layout(height=320)
        st.plotly_chart(fig3, use_container_width=True)

    st.divider()

    # ── Product mix within each geo ────────────────────────────────────
    st.subheader("Product Mix by Geography")
    st.caption("Account creations by product within each geography.")

    product_rows = []
    for g_idx, geo in enumerate(GEOS):
        for p_idx, prod in enumerate(PRODUCTS):
            product_rows.append({
                "geo": geo,
                "product": prod,
                "account_creations": float(hier.ac_gp[:, g_idx, p_idx].sum()),
            })
    prod_df = pd.DataFrame(product_rows)

    fig4 = px.bar(
        prod_df, x="geo", y="account_creations", color="product",
        color_discrete_map=_PRODUCT_COLORS,
        barmode="stack",
        labels={"account_creations": "Total Account Creations", "geo": "Geography"},
        title="Product mix by geography (full period)",
    )
    fig4.update_layout(height=360, legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig4, use_container_width=True)

    st.divider()

    # ── Summary table ──────────────────────────────────────────────────
    st.subheader("Geography Summary Table")
    metrics_df = prepare_metrics_table(hier.ac_gp, hier.spend_gp)
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    # ── Geo × channel spend heatmap ────────────────────────────────────
    st.subheader("Spend Heatmap — Geography × Channel")
    spend_geo_ch = hier.spend_gp.sum(axis=(0, 2))  # (G, C)
    heatmap_df = pd.DataFrame(
        spend_geo_ch,
        index=GEOS,
        columns=ALL_CHANNELS,
    )
    fig5 = px.imshow(
        heatmap_df,
        text_auto=".2s",
        color_continuous_scale="Blues",
        aspect="auto",
        title="Total spend by geography and channel ($)",
    )
    fig5.update_layout(height=350)
    st.plotly_chart(fig5, use_container_width=True)

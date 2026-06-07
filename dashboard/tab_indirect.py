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
    st.header("Indirect Effects — Generation → Capture")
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

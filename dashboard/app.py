"""Streamlit MMM Dashboard — 5-tab interface. Run: make dashboard"""

import sys
from pathlib import Path

# Streamlit adds the script's own directory to sys.path, not the project root.
# Insert project root so absolute imports (data.loader, model.*, etc.) work.
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import streamlit as st
from dashboard.io import (
    load_data, load_inference, make_mock_posterior, inference_to_posterior,
)


def main():
    st.set_page_config(page_title="Bayesian MMM Dashboard", page_icon="📊", layout="wide")
    st.title("Bayesian Marketing Mix Model")

    data = load_data()
    idata = load_inference()
    if idata is None:
        st.warning("⚠️ No trained model found (`inference_results.nc`). "
                   "Showing **demo mode** with a mock posterior. Run `uv run python train.py` to fit the model.")
        posterior = make_mock_posterior()
    else:
        st.success("✅ Showing results from the **trained** model posterior (`inference_results.nc`).")
        posterior = inference_to_posterior(idata, data)

    tabs = st.tabs([
        "📊 Current State", "📈 Channel Analysis", "🔗 Indirect Effects",
        "🔮 Forecasting", "🎯 Evaluation", "🏦 Multi-Stage", "🗺️ Geography",
    ])

    from dashboard.tab_current import render_current_state
    from dashboard.tab_channels import render_channel_analysis
    from dashboard.tab_indirect import render_indirect_effects
    from dashboard.tab_forecast import render_forecasting
    from dashboard.tab_eval import render_evaluation
    from dashboard.tab_multistage import render_multistage
    from dashboard.tab_geo import render_geo_analysis

    with tabs[0]: render_current_state(data, posterior)
    with tabs[1]: render_channel_analysis(data, posterior)
    with tabs[2]: render_indirect_effects(data, posterior)
    with tabs[3]: render_forecasting(data, posterior)
    with tabs[4]: render_evaluation(data, posterior)
    with tabs[5]: render_multistage(data, posterior)
    with tabs[6]: render_geo_analysis(data, posterior)


if __name__ == "__main__":
    main()

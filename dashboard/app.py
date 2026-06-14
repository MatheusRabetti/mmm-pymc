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
        st.success("✅ Showing results from the **trained** model posterior. "
                   "(On the live demo this is a thinned 100-draw posterior; the full "
                   "fit uses 500 draws × 4 chains.)")
        posterior = inference_to_posterior(idata, data)

    with st.expander("ℹ️  New here? How to read this dashboard", expanded=False):
        st.markdown(
            """
            **What this is.** A Marketing Mix Model (MMM) estimates how much of our
            **account creations** each marketing channel actually *caused* — separating
            paid impact from organic ("baseline") demand. It's built to answer:
            *what are we getting for our spend, and where should the next dollar go?*

            **Two-stage funnel.** Marketing drives **Account Creations** (Stage 1),
            which later convert into **Funded Accounts** (Stage 2) — see the Multi-Stage tab.

            **Everything has a range, not a single number.** The model is Bayesian, so each
            estimate comes with a **credible interval** (e.g. "50% CI" = we believe there's a
            50% chance the true value is in this band). Wider bands = more uncertainty.

            **Glossary**
            - **Baseline / organic** — demand we'd get with zero marketing.
            - **ROI** — incremental account creations per saturated $ of spend (higher = more efficient).
            - **Saturation** — diminishing returns: each extra $ does less than the last.
            - **Marginal ROI** — the value of the *next* dollar at the current spend level.
            - **Adstock / carryover** — ad effects build and decay over several days, not instantly.
            - **Incremental** — the lift that would not have happened without the spend.

            **Tabs, left to right:** Current State (where we are) → Channel Analysis →
            Indirect Effects → Multi-Stage funnel → Geography → Lift Tests (causal
            experiments) → Forecasting (what-if planning) → Evaluation (how much to trust
            the model).
            """
        )

    tabs = st.tabs([
        "📊 Current State", "📈 Channel Analysis", "🔗 Indirect Effects",
        "🏦 Multi-Stage", "🗺️ Geography", "🧪 Lift Tests",
        "🔮 Forecasting", "🎯 Evaluation",
    ])

    from dashboard.tab_current import render_current_state
    from dashboard.tab_channels import render_channel_analysis
    from dashboard.tab_indirect import render_indirect_effects
    from dashboard.tab_multistage import render_multistage
    from dashboard.tab_geo import render_geo_analysis
    from dashboard.tab_lift import render_lift_tests
    from dashboard.tab_forecast import render_forecasting
    from dashboard.tab_eval import render_evaluation

    with tabs[0]: render_current_state(data, posterior)
    with tabs[1]: render_channel_analysis(data, posterior)
    with tabs[2]: render_indirect_effects(data, posterior)
    with tabs[3]: render_multistage(data, posterior)
    with tabs[4]: render_geo_analysis(data, posterior)
    with tabs[5]: render_lift_tests(data, posterior)
    with tabs[6]: render_forecasting(data, posterior)
    with tabs[7]: render_evaluation(data, posterior)


if __name__ == "__main__":
    main()

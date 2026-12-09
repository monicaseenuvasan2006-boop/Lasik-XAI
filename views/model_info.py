import json

import pandas as pd
import streamlit as st

from common import ROOT, load_artifacts

_, _, meta = load_artifacts()
figs = ROOT / "outputs" / "figures"

st.title("Model & Validation")
st.caption("How the models were built, how well they perform, and how they behave across the whole cohort")

tab1, tab2, tab3 = st.tabs(["Performance", "Cohort explanations", "About & limitations"])

with tab1:
    t = meta["test_metrics"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Risk AUC", f"{t['risk']['AUC']:.3f}")
    m2.metric("Risk sensitivity", f"{t['risk']['sensitivity']:.1%}")
    m3.metric("Risk specificity", f"{t['risk']['specificity']:.1%}")
    m4.metric("Outcome MAE", f"{t['outcome']['MAE']:.2f} D")
    for name, f in [("Outcome models (post-op SE)", "regression_comparison.csv"),
                    ("Ectasia-risk models", "classification_comparison.csv")]:
        p = ROOT / "outputs" / f
        if p.exists():
            st.markdown(f"**{name}**")
            st.dataframe(pd.read_csv(p), hide_index=True, width="stretch")
    g = st.columns(3)
    for col, f in zip(g, ["risk_roc.png", "risk_calibration.png", "outcome_pred_vs_actual.png"]):
        if (figs / f).exists():
            col.image(str(figs / f), width="stretch")

with tab2:
    st.markdown("Behaviour of the models across the held-out test cohort.")
    for title, files in [("Ectasia-risk model", ["shap_summary_risk.png", "shap_dependence_rsb.png"]),
                         ("Outcome model", ["shap_summary_outcome.png"])]:
        st.subheader(title)
        cols = st.columns(len(files))
        for col, f in zip(cols, files):
            if (figs / f).exists():
                col.image(str(figs / f), width="stretch")
    xai = ROOT / "outputs" / "xai_results.json"
    if xai.exists():
        s = json.loads(xai.read_text())["stability_risk_xgb"]
        st.subheader("Explanation quality")
        st.write(f"Bootstrap stability of the risk model's feature ranking: mean Spearman "
                 f"**{s['mean_pairwise_spearman']:.2f}**, top-3 overlap **{s['top3_overlap']:.0%}** "
                 f"({s['bootstraps']} retrained models).")

with tab3:
    st.markdown(
        f"""
**Deployed models:** outcome = *{meta['outcome_model']}*, risk = *{meta['risk_model']}*.

**Data:** simulated from published clinical rules of thumb, so performance and explanations demonstrate the
pipeline, not real-world accuracy. Ectasia prevalence is enriched (~{meta['prevalence']:.0%}) far above real-world rates.

**Risk tiers:** *High* ≥ the threshold giving {meta['target_sensitivity']:.0%} cross-validated sensitivity;
*Moderate* ≥ half of it.

**Limitations:** no external or clinical validation; counterfactuals are model-based associations over a coarse
grid; retrain on real, ethics-approved data before any clinical claims.
"""
    )

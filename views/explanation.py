import streamlit as st

from common import load_artifacts, make_explanation, patient_header, require_assessment, shap_unit, waterfall

risk_model, outcome_model, meta = load_artifacts()
a = require_assessment()
patient_header(a, "Explanation", "Step 3 of 3")

st.markdown(
    "Each bar shows how much one parameter moved the prediction away from the cohort average. "
    "**Red pushes the prediction up, blue pulls it down.** The values on the left are this patient's inputs."
)

tab_r, tab_o = st.tabs(["Ectasia risk", "Post-op refraction"])

with tab_r:
    st.metric("Estimated ectasia risk", f"{a['p_risk']:.1%}")
    waterfall(make_explanation(risk_model, a["X"])[0], max_display=10)
    st.caption(f"Contributions are in {shap_unit(risk_model)} (positive = higher ectasia risk). "
               "Derived parameters such as residual stromal bed share credit with the raw values they are "
               "computed from (CCT, ablation depth).")

with tab_o:
    st.metric("Predicted post-op spherical equivalent", f"{a['post_se']:+.2f} D")
    waterfall(make_explanation(outcome_model, a["X"])[0], max_display=8)
    st.caption("Contributions are in dioptres relative to the average predicted outcome.")

st.divider()
b1, b2, b3 = st.columns(3)
if b1.button("← Back to report", width="stretch"):
    st.switch_page("views/results.py")
if b2.button("🛠️  Plan options", type="primary", width="stretch"):
    st.switch_page("views/plan.py")
if b3.button("✏️  Edit patient data", width="stretch"):
    st.switch_page("views/intake.py")

import streamlit as st

from common import counterfactuals, load_artifacts, patient_header, require_assessment, tier_badge

risk_model, outcome_model, meta = load_artifacts()
a = require_assessment()
patient_header(a, "Plan Options", "What-if analysis")

st.markdown(
    "The model re-scores the patient under alternative planning settings (optical zone, flap thickness, "
    "correction %) and lists the **smallest changes** that move the patient to a lower risk tier."
)

r = a["row"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Current risk", f"{a['p_risk']:.1%}")
c2.metric("Optical zone", f"{r['optical_zone']:.2f} mm")
c3.metric("Flap", f"{r['flap_thickness']:.0f} µm")
c4.metric("Correction", f"{r['correction_fraction']:.0%}")
st.markdown(tier_badge(a["tier"]), unsafe_allow_html=True)
st.write("")

tier, _, cf = counterfactuals(r, risk_model, outcome_model, meta)
if tier == "Low":
    st.success("Risk is already in the low tier - no plan adjustment is needed according to the model.")
elif cf.empty:
    st.info("None of the tested plan adjustments lowers the estimated risk.")
else:
    if cf["Reaches target"].any():
        st.subheader("Options that lower the risk tier")
    else:
        st.warning("No tested adjustment reaches a lower tier. The options below are the lowest-risk "
                   "alternatives found. Consider other modalities (e.g. surface ablation, SMILE, ICL) or not "
                   "proceeding - that judgement belongs to the clinician.")
        st.subheader("Lowest-risk alternatives found")
    st.dataframe(cf.drop(columns=["Reaches target"]), hide_index=True, width="stretch")
    st.caption("Lower correction % reduces ablation (safer) but leaves residual refractive error - check the "
               "predicted post-op SE. Smaller optical zones can increase night-vision symptoms in large pupils; "
               "this is not modelled. Results are model-based associations, not causal estimates.")

st.divider()
b1, b2 = st.columns(2)
if b1.button("← Back to report", width="stretch"):
    st.switch_page("views/results.py")
if b2.button("✏️  Edit patient data", width="stretch"):
    st.switch_page("views/intake.py")

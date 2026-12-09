import pandas as pd
import streamlit as st

from common import DISCLAIMER, load_artifacts

_, _, meta = load_artifacts()

st.title("👁️ LASIK Decision Support")
st.caption("Explainable AI for personalised post-operative outcome and ectasia-risk prediction")
st.warning(DISCLAIMER)

if st.button("➕  Start new patient assessment", type="primary"):
    st.switch_page("views/intake.py")

st.subheader("How it works")
c1, c2, c3 = st.columns(3)
steps = [
    ("1 · Enter patient data", "Pre-operative measurements and the planned treatment go into one form."),
    ("2 · Review the risk report", "See the predicted ectasia risk, risk tier and expected post-op refraction."),
    ("3 · Understand and adjust", "SHAP shows why the model says what it says; plan options show what could lower the risk."),
]
for col, (head, body) in zip((c1, c2, c3), steps):
    with col, st.container(border=True):
        st.markdown(f"**{head}**")
        st.caption(body)

st.subheader("Recent assessments (this session)")
hist = st.session_state.get("history", [])
if hist:
    st.dataframe(pd.DataFrame(hist[::-1]), hide_index=True, width="stretch")
else:
    st.caption("No assessments yet.")

st.subheader("Model snapshot (held-out test set)")
t = meta["test_metrics"]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Risk AUC", f"{t['risk']['AUC']:.3f}")
m2.metric("Risk sensitivity", f"{t['risk']['sensitivity']:.0%}")
m3.metric("Risk specificity", f"{t['risk']['specificity']:.0%}")
m4.metric("Outcome MAE", f"{t['outcome']['MAE']:.2f} D")

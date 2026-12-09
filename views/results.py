import pandas as pd
import streamlit as st

from common import (FEATURES, LABELS, load_artifacts, make_explanation, patient_header,
                    require_assessment, tier_badge, top_drivers)

risk_model, outcome_model, meta = load_artifacts()
a = require_assessment()
patient_header(a, "Risk Report", "Step 2 of 3")

for w in a["warnings"]:
    st.info(w)

# ---- headline numbers
c1, c2, c3 = st.columns(3)
with c1, st.container(border=True):
    st.caption("Ectasia risk (model estimate)")
    st.markdown(f'<div class="big-number">{a["p_risk"]:.1%}</div>', unsafe_allow_html=True)
with c2, st.container(border=True):
    st.caption("Risk tier")
    st.markdown(f'<div style="padding-top:.6rem">{tier_badge(a["tier"])}</div>', unsafe_allow_html=True)
    st.caption(f"Moderate ≥ {meta['risk_threshold_moderate']:.1%} · High ≥ {meta['risk_threshold_high']:.1%}")
with c3, st.container(border=True):
    st.caption("Predicted post-op spherical equivalent")
    st.markdown(f'<div class="big-number">{a["post_se"]:+.2f} D</div>', unsafe_allow_html=True)
    st.caption(f"Approx. 90% interval: {a['lo']:+.2f} to {a['hi']:+.2f} D")

msg = {
    "Low": (st.success, "Estimated risk is in the **low** range for this model."),
    "Moderate": (st.warning, "Estimated risk is **moderate** - review the explanation and plan options."),
    "High": (st.error, "Estimated risk is **high** - the model flags this patient for careful review."),
}[a["tier"]]
msg[0](msg[1])

# ---- surgical metrics
st.subheader("Key surgical metrics")
d1, d2, d3 = st.columns(3)
with d1, st.container(border=True):
    st.metric("Ablation depth", f"{a['abl']:.0f} µm")
with d2, st.container(border=True):
    st.metric("Residual stromal bed", f"{a['rsb']:.0f} µm",
              "below 300 µm" if a["rsb"] < 300 else "≥ 300 µm",
              delta_color="inverse" if a["rsb"] < 300 else "normal")
with d3, st.container(border=True):
    st.metric("Percent tissue altered", f"{a['pta']:.1%}", "≥ 40%" if a["pta"] >= 0.40 else "< 40%",
              delta_color="inverse" if a["pta"] >= 0.40 else "normal")
st.caption("RSB ≥ 300 µm and PTA < 40% are commonly cited screening rules of thumb; "
           "the model learns its own risk surface from the data.")

# ---- main reasons
st.subheader("Main reasons for this risk estimate")
exp_r = make_explanation(risk_model, a["X"])[0]
up, down = top_drivers(exp_r)
r1, r2 = st.columns(2)
with r1, st.container(border=True):
    st.markdown("**Pushing risk up**")
    st.markdown("\n".join(f"- {t}" for t in up) or "- none")
with r2, st.container(border=True):
    st.markdown("**Pulling risk down**")
    st.markdown("\n".join(f"- {t}" for t in down) or "- none")

# ---- inputs (read-only) + actions
with st.expander("Patient data used for this assessment"):
    rows = [(LABELS[c], f"{a['X'][c].iloc[0]:.2f}") for c in FEATURES]
    st.dataframe(pd.DataFrame(rows, columns=["Parameter", "Value"]), hide_index=True, width="stretch")

report = pd.DataFrame([{
    "patient": a["pid"], "assessed": a["time"],
    **{LABELS[c]: float(a["X"][c].iloc[0]) for c in FEATURES},
    "ectasia_risk": round(a["p_risk"], 4), "risk_tier": a["tier"], "predicted_post_op_SE_D": round(a["post_se"], 2),
}])

st.divider()
b1, b2, b3, b4 = st.columns(4)
if b1.button("✏️  Edit patient data", width="stretch"):
    st.switch_page("views/intake.py")
if b2.button("🧠  Full explanation", type="primary", width="stretch"):
    st.switch_page("views/explanation.py")
if b3.button("🛠️  Plan options", width="stretch"):
    st.switch_page("views/plan.py")
b4.download_button("⬇️  Download report (CSV)", report.to_csv(index=False), f"report_{a['pid']}.csv",
                   "text/csv", width="stretch")

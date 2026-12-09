"""Shared helpers for the multi-page LASIK decision-support app."""
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
import pandas as pd
import shap
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from explain import GRID, counterfactuals, make_explanation, risk_tier, shap_unit, top_drivers  # noqa: E402,F401
from features import FEATURES, LABELS, derive  # noqa: E402

DISCLAIMER = (
    "**Research prototype - not a medical device.** Trained on *simulated* data to demonstrate the "
    "method. It has not been clinically validated and must not be used for real patient decisions."
)

TIER_COLORS = {"Low": "#15803d", "Moderate": "#b45309", "High": "#b91c1c"}

# Widget-state keys -> defaults (keys are prefixed f_ so they never clash with other state)
DEFAULTS = dict(
    f_pid="", f_age=31, f_sex="Female", f_sphere=-4.5, f_cyl=-0.75, f_cct=545, f_k=43.5,
    f_pupil=5.5, f_topo=0.15, f_dry=False, f_oz=6.5, f_flap=110.0, f_frac=1.0,
)

PRESETS = {
    "Low-risk example": dict(f_pid="DEMO-LOW", f_age=40, f_sex="Male", f_sphere=-2.0, f_cyl=-0.5, f_cct=590,
                             f_k=43.0, f_pupil=5.0, f_topo=0.05, f_dry=False, f_oz=6.5, f_flap=110.0, f_frac=1.0),
    "Moderate-risk example": dict(f_pid="DEMO-MID", f_age=30, f_sex="Female", f_sphere=-6.0, f_cyl=-1.0, f_cct=540,
                                  f_k=44.5, f_pupil=6.0, f_topo=0.20, f_dry=True, f_oz=6.5, f_flap=110.0, f_frac=1.0),
    "High-risk example": dict(f_pid="DEMO-HIGH", f_age=21, f_sex="Female", f_sphere=-8.0, f_cyl=-1.5, f_cct=500,
                              f_k=46.5, f_pupil=6.5, f_topo=0.55, f_dry=False, f_oz=6.5, f_flap=110.0, f_frac=1.0),
}


# ------------------------------------------------------------------ styling & layout
def inject_css():
    st.markdown(
        """
        <style>
        .block-container {padding-top: 2rem; max-width: 1150px;}
        .tier {color:#fff; padding:4px 16px; border-radius:999px; font-weight:600; font-size:1.05rem;}
        .big-number {font-size:2.6rem; font-weight:700; line-height:1.1;}
        .muted {opacity:.65; font-size:.9rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def tier_badge(tier: str) -> str:
    return f'<span class="tier" style="background:{TIER_COLORS[tier]}">{tier} risk</span>'


# ------------------------------------------------------------------ models
@st.cache_resource
def load_artifacts():
    meta = json.loads((ROOT / "models" / "meta.json").read_text())
    return (joblib.load(ROOT / "models" / "risk_model.joblib"),
            joblib.load(ROOT / "models" / "outcome_model.joblib"), meta)


# ------------------------------------------------------------------ patient state
def init_widget_state():
    """(Re)load form widgets from the last submitted inputs.

    Streamlit drops widget state when a page is left, so the saved copy in
    `patient_inputs` is what lets "Edit patient data" come back pre-filled.
    """
    saved = st.session_state.get("patient_inputs", {})
    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = saved.get(k, v)
    if not st.session_state["f_pid"]:
        st.session_state["f_pid"] = f"P-{len(st.session_state.get('history', [])) + 1:04d}"


def apply_preset(values: dict):
    for k, v in values.items():
        st.session_state[k] = v


def inputs_to_row(i: dict) -> dict:
    return dict(
        age=i["f_age"], sex=int(i["f_sex"] == "Male"), sphere=i["f_sphere"], cylinder=i["f_cyl"],
        cct=i["f_cct"], k_mean=i["f_k"], pupil_size=i["f_pupil"], optical_zone=i["f_oz"],
        flap_thickness=i["f_flap"], correction_fraction=i["f_frac"],
        dry_eye_history=int(i["f_dry"]), topo_asymmetry=i["f_topo"],
    )


def build_assessment(inputs: dict) -> dict:
    """Run both models once and store everything the report pages need."""
    risk_model, outcome_model, meta = load_artifacts()
    row = inputs_to_row(inputs)
    X = derive(pd.DataFrame([row]))[FEATURES]
    p_risk = float(risk_model.predict_proba(X)[:, 1][0])
    post_se = float(outcome_model.predict(X)[0])
    se = float(X["spherical_equiv"].iloc[0])

    warns = []
    lo_r, hi_r = meta["train_ranges"]["spherical_equiv"]
    if not (lo_r - 0.5 <= se <= hi_r + 0.5):
        warns.append(f"Spherical equivalent ({se:.2f} D) is outside the range the model was trained on "
                     f"({lo_r:.1f} to {hi_r:.1f} D). Interpret with caution.")
    if row["optical_zone"] < row["pupil_size"]:
        warns.append("Optical zone is smaller than the pupil size - night-vision symptoms are more likely "
                     "(not modelled).")

    a = dict(
        pid=inputs["f_pid"], time=datetime.now().strftime("%d %b %Y, %H:%M"), inputs=dict(inputs), row=row, X=X,
        p_risk=p_risk, tier=risk_tier(p_risk, meta), post_se=post_se,
        lo=post_se + meta["residual_q05"], hi=post_se + meta["residual_q95"],
        se=se, abl=float(X["ablation_depth"].iloc[0]), rsb=float(X["rsb"].iloc[0]),
        pta=float(X["pta"].iloc[0]), warnings=warns,
    )
    st.session_state["patient_inputs"] = dict(inputs)
    st.session_state["assessment"] = a
    st.session_state.setdefault("history", []).append({
        "Time": a["time"], "Patient": a["pid"], "Age": inputs["f_age"],
        "Spherical eq. (D)": round(se, 2), "Ectasia risk (%)": round(p_risk * 100, 1),
        "Tier": a["tier"], "Pred. post-op SE (D)": round(post_se, 2),
    })
    return a


def require_assessment() -> dict:
    a = st.session_state.get("assessment")
    if a is None:
        st.info("No patient has been assessed yet. Enter the patient data first.")
        if st.button("Go to New Patient", type="primary"):
            st.switch_page("views/intake.py")
        st.stop()
    return a


def patient_header(a: dict, title: str, step: str):
    st.title(title)
    st.caption(f"{step} · Patient **{a['pid']}** · assessed {a['time']}")


def waterfall(exp_row, max_display=10):
    plt.figure()
    shap.plots.waterfall(exp_row, max_display=max_display, show=False)
    fig = plt.gcf()
    st.pyplot(fig, clear_figure=True)
    plt.close("all")

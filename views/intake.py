import streamlit as st

from common import DEFAULTS, GRID, PRESETS, apply_preset, build_assessment, init_widget_state

st.title("New Patient")
st.caption("Step 1 of 3 · Enter the pre-operative data and the planned treatment")

init_widget_state()

with st.expander("Try an example patient"):
    cols = st.columns(len(PRESETS))
    for col, (name, vals) in zip(cols, PRESETS.items()):
        col.button(name, on_click=apply_preset, args=(vals,), key=f"preset_{name}", width="stretch")

with st.form("intake_form", border=False):
    with st.container(border=True):
        st.subheader("Patient")
        c1, c2, c3 = st.columns(3)
        c1.text_input("Patient ID / reference", key="f_pid", help="Use a reference code, not a name.")
        c2.slider("Age (years)", 18, 55, key="f_age")
        c3.radio("Sex", ["Female", "Male"], horizontal=True, key="f_sex")

    with st.container(border=True):
        st.subheader("Refraction")
        c1, c2 = st.columns(2)
        c1.number_input("Sphere (D)", -10.0, 1.0, step=0.25, key="f_sphere")
        c2.number_input("Cylinder (D, minus convention)", -3.0, 0.0, step=0.25, key="f_cyl")

    with st.container(border=True):
        st.subheader("Cornea & eye")
        c1, c2, c3 = st.columns(3)
        c1.number_input("Central corneal thickness (µm)", 460, 640, step=1, key="f_cct")
        c2.number_input("Mean keratometry (D)", 38.0, 50.0, step=0.1, key="f_k")
        c3.number_input("Scotopic pupil size (mm)", 3.5, 8.0, step=0.1, key="f_pupil")
        c4, c5 = st.columns([2, 1])
        c4.slider("Topographic asymmetry index (0-1)", 0.0, 1.0, step=0.01, key="f_topo",
                  help="Simulated index: higher = more suspicious topography.")
        c5.checkbox("History of dry eye", key="f_dry")

    with st.container(border=True):
        st.subheader("Planned treatment")
        c1, c2, c3 = st.columns(3)
        c1.select_slider("Optical zone (mm)", GRID["optical_zone"], key="f_oz")
        c2.select_slider("Flap thickness (µm)", GRID["flap_thickness"], key="f_flap")
        c3.select_slider("Planned correction", GRID["correction_fraction"], key="f_frac",
                         format_func=lambda v: f"{v:.0%}")

    submitted = st.form_submit_button("Generate assessment  →", type="primary")

if submitted:
    build_assessment({k: st.session_state[k] for k in DEFAULTS})
    st.switch_page("views/results.py")

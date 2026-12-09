"""Explainable AI clinical decision support for personalised LASIK outcome & risk prediction.

Run:  streamlit run app.py
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="LASIK XAI Decision Support", page_icon="👁️", layout="wide")

from common import inject_css  # noqa: E402

inject_css()

if not (ROOT / "models" / "meta.json").exists():
    st.error("Models not found. Run `python train.py` first.")
    st.stop()

pages = {
    "": [st.Page("views/home.py", title="Dashboard", icon=":material/home:", default=True)],
    "Assessment": [
        st.Page("views/intake.py", title="New Patient", icon=":material/person_add:"),
        st.Page("views/results.py", title="Risk Report", icon=":material/assignment:"),
        st.Page("views/explanation.py", title="Explanation", icon=":material/psychology:"),
        st.Page("views/plan.py", title="Plan Options", icon=":material/tune:"),
    ],
    "System": [st.Page("views/model_info.py", title="Model & Validation", icon=":material/analytics:")],
}
nav = st.navigation(pages)

with st.sidebar:
    st.divider()
    a = st.session_state.get("assessment")
    if a:
        st.caption(f"Current patient: **{a['pid']}**")
    st.caption("Research prototype - not a medical device.")

nav.run()

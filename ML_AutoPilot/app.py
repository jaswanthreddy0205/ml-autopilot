"""ML AutoPilot entry point. Run with: streamlit run app.py"""
import streamlit as st

from modules import (data_cleaning, eda, evaluation, model_optimization, model_selection,
                     preprocessing, train_test_split, upload)
from utils import style
from utils.session_manager import STEPS, go_to, init_state, ready, reset_project

PAGES = [upload.render, eda.render, data_cleaning.render, preprocessing.render,
         train_test_split.render, model_selection.render, model_optimization.render,
         evaluation.render]
GROUPS = [("📁 1-2 · Upload & Explore", 0, 1), ("🧪 3-5 · Clean, Preprocess & Split", 2, 4),
          ("⚙️ 6-7 · Model & Optimize", 5, 6), ("🏆 8 · Results & Predict", 7, 7)]
TIPS = ["Check class balance before trusting accuracy.",
        "Look for columns that leak the answer, such as IDs."]

st.set_page_config(page_title="ML AutoPilot", page_icon="🤖", layout="wide")
init_state()
state = st.session_state
state.chart_count = 0
style.apply()

with st.sidebar:
    st.html("<div class='brand side'><span class='logo'>🤖</span><div>ML AutoPilot"
            "<div class='muted'>Automate • Explore • Predict</div></div></div>")
    st.progress(len(state.done) / len(STEPS),
                text=f"Pipeline progress {len(state.done)}/{len(STEPS)}")
    for i, label in enumerate(STEPS):
        st.button(f"**{label}**  \n{style.SUBTITLES[i]}", key=f"nav{i}", width="stretch",
                  disabled=not ready(i), on_click=go_to, args=(i,))
    st.button("Reset project", width="stretch", on_click=reset_project)
    st.info(f"**Smart tip**\n\n{TIPS[state.step % len(TIPS)]}")

st.html("<div class='brand'><span class='logo'>🤖</span><div>ML AutoPilot<div class='muted'>"
        "Machine Learning Automation: build, train and optimize your model with ease</div></div></div>")
st.html("<div class='hero'><b>From Raw Data to Tuned Intelligence</b><div class='muted'>"
        "Explore distributions, build leak-free pipelines, benchmark algorithms and export "
        "ready-to-use models.</div></div>")
for column, (label, first, last) in zip(st.columns(4), GROUPS):
    column.button(label, key=f"group{first}", width="stretch", disabled=not ready(first),
                  type="primary" if first <= state.step <= last else "secondary",
                  on_click=go_to, args=(first,))

with st.container(border=True):
    PAGES[state.step]()

back, _, forward = st.columns([1, 2, 1])
if state.step > 0:
    back.button("← Back", width="stretch", on_click=go_to, args=(state.step - 1,))
following = state.step + 1
if following < len(STEPS):
    forward.button(f"Next: {STEPS[following]} →", key="next", type="primary", width="stretch",
                   disabled=not ready(following), on_click=go_to, args=(following,))
    if not ready(following):
        st.caption({5: "Click Split data to continue.", 6: "Click Train models to continue."}
                   .get(following, "Load a dataset to continue."))

"""Keeps the workflow state across Streamlit reruns."""
import streamlit as st

STEPS = ["Upload Dataset", "EDA", "Data Cleaning", "Preprocessing",
         "Train-Test Split", "Model Selection", "Model Optimization",
         "Results & Download"]
DEFAULTS = {"step": 0, "df": None, "clean_df": None, "split": None, "results": {},
            "prep": ("StandardScaler", "OneHotEncoder"), "name": None, "done": set(), "uploader_key": 0}


def init_state():
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value.copy() if isinstance(value, (set, dict)) else value


def set_dataset(df, name):
    """Store a new dataset and clear progress that belonged to the old one."""
    st.session_state.update(df=df, name=name, clean_df=None, done={0})
    clear_split()


def current_data():
    clean = st.session_state.clean_df
    return st.session_state.df if clean is None else clean


def clear_models():
    st.session_state.results = {}
    st.session_state.done -= {5, 6, 7}


def clear_split():
    st.session_state.split = None
    st.session_state.done -= {4}
    clear_models()


def ready(step):
    """True when the earlier work needed by a step exists."""
    if step == 0:
        return True
    if step <= 4:
        return st.session_state.df is not None
    if step == 5:
        return st.session_state.split is not None
    return bool(st.session_state.results)


def reset_project():
    key = st.session_state.uploader_key + 1
    st.session_state.clear()
    init_state()
    st.session_state.uploader_key = key


def go_to(step):
    st.session_state.step = step

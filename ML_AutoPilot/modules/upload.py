"""Step 1: load a CSV or a sample dataset."""
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer

from utils.helpers import read_csv
from utils.session_manager import set_dataset

FOLDER = Path(__file__).resolve().parent.parent / "samples"
SAMPLES = {"🧬 Breast Cancer": lambda: load_breast_cancer(as_frame=True).frame,
           "🏠 House Prices": lambda: pd.read_csv(FOLDER / "house_prices.csv"),
           "📉 Customer Churn": lambda: pd.read_csv(FOLDER / "customer_churn.csv")}


def _load_upload(key):
    file = st.session_state[key]
    if file is None:
        return
    try:
        set_dataset(read_csv(file), file.name)
    except Exception as error:
        st.session_state.upload_error = f"Could not read {file.name}: {error}"


def _load_sample(name):
    set_dataset(SAMPLES[name](), name)


def render():
    st.subheader("Upload your dataset")
    left, right = st.columns([3, 2])
    with left:
        key = f"upload_{st.session_state.uploader_key}"
        st.file_uploader("Drag and drop a CSV, or browse", type=["csv"], key=key,
                         on_change=_load_upload, args=(key,))
        st.caption("Or start with a ready-made dataset")
        for column, name in zip(st.columns(3), SAMPLES):
            column.button(name, width="stretch", on_click=_load_sample, args=(name,))
    if "upload_error" in st.session_state:
        st.error(st.session_state.pop("upload_error"))
    df = st.session_state.df
    if df is None:
        right.info("**Waiting for a dataset**\n\nUpload a file or pick a sample to unlock the pipeline.")
        return
    right.success(f"Loaded {st.session_state.name}")
    a, b = right.columns(2)
    a.metric("Rows", f"{df.shape[0]:,}")
    b.metric("Columns", df.shape[1])
    st.write("First five rows")
    st.dataframe(df.head(), width="stretch")
    st.write("Column types")
    st.dataframe(pd.DataFrame({"Column": df.columns, "Type": df.dtypes.astype(str).values}),
                 hide_index=True, width="stretch")

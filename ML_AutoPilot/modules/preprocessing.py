"""Step 4: choose scaling and encoding. Fitting happens later, on training data only."""
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MaxAbsScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder,
                                   RobustScaler, StandardScaler)

from utils.helpers import split_columns
from utils.session_manager import clear_models

SCALERS = {"StandardScaler": StandardScaler, "MinMaxScaler": MinMaxScaler,
           "RobustScaler": RobustScaler, "MaxAbsScaler": MaxAbsScaler}
ENCODERS = ["OneHotEncoder", "OrdinalEncoder"]


def build(X, scaler, encoder):
    numeric, categorical = split_columns(X)
    encode = (OneHotEncoder(handle_unknown="ignore", sparse_output=False) if encoder == ENCODERS[0]
              else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    return ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", SCALERS[scaler]())]), numeric),
        ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                          ("encode", encode)]), categorical)])


def render():
    st.subheader("Preprocessing")
    old_scaler, old_encoder = st.session_state.prep
    scaler = st.selectbox("Numerical scaling", list(SCALERS), index=list(SCALERS).index(old_scaler))
    encoder = st.selectbox("Categorical encoding", ENCODERS, index=ENCODERS.index(old_encoder))
    st.caption("The defaults work well. The target column is not scaled.")
    if st.button("Save preprocessing", type="primary"):
        st.session_state.prep = (scaler, encoder)
        clear_models()
        st.session_state.done.add(3)
        st.rerun()
    if 3 in st.session_state.done:
        st.success(f"Saved: {st.session_state.prep[0]} and {st.session_state.prep[1]}")

"""Step 5: choose the target and split the data."""
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from utils.helpers import split_columns
from utils.session_manager import clear_models, current_data

PROBLEMS = ["Classification", "Regression"]


def make_split(df, target, problem, size, seed):
    df = df.dropna(subset=[target])
    X, y = df.drop(columns=target), df[target]
    if problem == "Regression" and not pd.api.types.is_numeric_dtype(y):
        raise ValueError("Regression needs a numerical target.")
    if y.nunique() < 2 or X.shape[1] == 0:
        raise ValueError("Need at least one feature and two different target values.")
    ids = [c for c in split_columns(X)[1] if X[c].nunique() == len(X)]
    X = X.drop(columns=ids)
    X = X.astype({c: object for c in split_columns(X)[1]})
    stratify = y if problem == "Classification" and y.value_counts().min() >= 2 else None
    parts = train_test_split(X, y, test_size=size, random_state=seed, stratify=stratify)
    return dict(zip(["X_train", "X_test", "y_train", "y_test"], parts),
                problem=problem, target=target, seed=seed)


def render():
    df = current_data()
    st.subheader("Train-test split")
    target = st.selectbox("Target column", df.columns, index=len(df.columns) - 1)
    y = df[target]
    guess = 0 if (not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y)
                  or y.nunique() <= 10) else 1
    problem = st.radio("Problem type (detected automatically)", PROBLEMS, index=guess,
                       horizontal=True, key=f"problem_{target}")
    size = st.selectbox("Test size", [0.2, 0.25, 0.3], format_func=lambda v: f"{v:.0%}")
    seed = int(st.number_input("Random state", 0, 9999, 42))
    if st.button("Split data", type="primary"):
        try:
            split = make_split(df, target, problem, size, seed)
        except ValueError as error:
            st.error(str(error))
        else:
            clear_models()
            st.session_state.split = split
            st.session_state.done.add(4)
            st.rerun()
    split = st.session_state.split
    if split:
        st.success(f"{split['problem']}, target: {split['target']}")
        for column, name in zip(st.columns(4), ["X_train", "X_test", "y_train", "y_test"]):
            column.metric(name, str(split[name].shape))
        total = len(split["X_train"]) + len(split["X_test"])
        st.write(f"Training {len(split['X_train']) / total:.0%}, "
                 f"testing {len(split['X_test']) / total:.0%}")

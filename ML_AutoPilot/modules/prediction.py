"""Predict on new data with the chosen pipeline."""
import streamlit as st

from utils.helpers import read_csv, split_columns


def render(pipe):
    st.subheader("Predict new data")
    file = st.file_uploader("CSV with the same feature columns", type=["csv"], key="predict_file")
    if file is None:
        return
    try:
        data = read_csv(file)
        train = st.session_state.split["X_train"]
        missing = [c for c in train.columns if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(map(str, missing))}")
            return
        X = data[train.columns].astype({c: object for c in split_columns(train)[1]})
        data["prediction"] = pipe.predict(X)
        st.dataframe(data.head(50), width="stretch")
        st.download_button("Download predictions", data.to_csv(index=False), "predictions.csv")
    except Exception as error:
        st.error(f"Prediction failed: {error}")

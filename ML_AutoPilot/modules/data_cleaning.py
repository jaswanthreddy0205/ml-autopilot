"""Step 3: find and fix data quality problems on a copy of the data."""
import pandas as pd
import streamlit as st

from utils.helpers import split_columns
from utils.session_manager import clear_split

KEEP_MISSING = "Keep as is"
STRATEGIES = [KEEP_MISSING, "Remove rows", "Fill with mean/mode", "Fill with median/mode"]


def iqr_limits(series):
    q1, q3 = series.quantile([0.25, 0.75])
    spread = 1.5 * (q3 - q1)
    return q1 - spread, q3 + spread


def numeric_like(df):
    """Text columns where at least 80% of the values are really numbers."""
    found = []
    for column in split_columns(df)[1]:
        values = df[column].dropna()
        if len(values) and pd.to_numeric(values, errors="coerce").notna().mean() >= 0.8:
            found.append(column)
    return found


def clean(df, convert, drop_constant, duplicates, missing, outliers, outlier_columns):
    out = df.copy()
    for column in convert:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    if drop_constant:
        out = out.loc[:, out.nunique(dropna=False) > 1]
    if duplicates:
        out = out.drop_duplicates()
    numeric, categorical = split_columns(out)
    if missing == "Remove rows":
        out = out.dropna()
    elif missing != KEEP_MISSING:
        for column in numeric:
            fill = out[column].mean() if "mean" in missing else out[column].median()
            out[column] = out[column].fillna(fill)
        for column in categorical:
            mode = out[column].mode()
            if len(mode):
                out[column] = out[column].fillna(mode.iloc[0])
    for column in outlier_columns:
        if column not in out or outliers == "Keep":
            continue
        low, high = iqr_limits(out[column])
        if outliers == "Cap":
            out[column] = out[column].clip(low, high)
        else:
            out = out[out[column].between(low, high) | out[column].isna()]
    return out.reset_index(drop=True)


def summary(df):
    return [len(df), df.shape[1], int(df.isna().sum().sum()), int(df.duplicated().sum())]


def render():
    df = st.session_state.df
    numeric, _ = split_columns(df)
    st.subheader("Data cleaning")

    report = []
    for column in df.columns:
        low, high = iqr_limits(df[column]) if column in numeric else (None, None)
        report.append({"Column": column, "Missing": int(df[column].isna().sum()),
                       "Outliers": int(((df[column] < low) | (df[column] > high)).sum())
                       if column in numeric else 0,
                       "Constant": df[column].nunique(dropna=False) <= 1})
    st.dataframe(pd.DataFrame(report), hide_index=True, width="stretch")
    st.write(f"Duplicate rows: {int(df.duplicated().sum())}")

    suspects = numeric_like(df)
    convert = st.multiselect("Text columns to convert to numbers (other text becomes missing)",
                             suspects, default=suspects)
    missing = st.selectbox("Missing values", STRATEGIES, index=0)
    duplicates = st.checkbox("Remove duplicate rows", value=True)
    drop_constant = st.checkbox("Remove constant columns", value=True)
    outliers = st.radio("Outliers (IQR method)", ["Keep", "Remove", "Cap"], horizontal=True)
    outlier_columns = st.multiselect("Columns for outlier handling", numeric,
                                     disabled=outliers == "Keep")

    if st.button("Apply cleaning", type="primary"):
        st.session_state.clean_df = clean(df, convert, drop_constant, duplicates,
                                          missing, outliers, outlier_columns)
        clear_split()
        st.session_state.done.add(2)
        st.rerun()

    cleaned = st.session_state.clean_df
    if cleaned is not None:
        st.success("Cleaned copy saved. Your original data is unchanged.")
        st.dataframe(pd.DataFrame({"Measure": ["Rows", "Columns", "Missing values", "Duplicates"],
                                   "Before": summary(df), "After": summary(cleaned)}),
                     hide_index=True, width="stretch")
        st.download_button("Download cleaned CSV", cleaned.to_csv(index=False),
                           "cleaned_data.csv", "text/csv")

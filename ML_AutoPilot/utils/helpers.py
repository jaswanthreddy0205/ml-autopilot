"""Shared data helpers."""
import pandas as pd


def split_columns(df):
    numeric = df.select_dtypes(include="number").columns.tolist()
    return numeric, [c for c in df.columns if c not in numeric]


def read_csv(file):
    """Read a CSV, retrying with a Windows encoding, and reject empty data."""
    try:
        df = pd.read_csv(file)
    except UnicodeDecodeError:
        file.seek(0)
        df = pd.read_csv(file, encoding="cp1252")
    if df.empty:
        raise ValueError("The file has no data rows.")
    return df

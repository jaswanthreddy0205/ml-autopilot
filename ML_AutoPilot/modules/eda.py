"""Step 2: automatic exploratory analysis."""
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.helpers import split_columns
from utils.visualizations import COLORS, frequencies, heatmap, show


def render():
    df = st.session_state.df
    numeric, categorical = split_columns(df)
    st.session_state.done.add(1)
    st.subheader("Exploratory data analysis")
    values = [("Rows", len(df)), ("Columns", df.shape[1]), ("Numerical", len(numeric)),
              ("Categorical", len(categorical)), ("Duplicates", int(df.duplicated().sum())),
              ("Missing values", int(df.isna().sum().sum()))]
    for i in range(0, 6, 3):
        for column, (label, value) in zip(st.columns(3), values[i:i + 3]):
            column.metric(label, f"{value:,}")

    visual_tab, stats_tab, chart_tab = st.tabs(["Visual dashboard", "Statistics", "Custom chart"])
    with visual_tab:
        _dashboard(df, numeric, categorical)
    with stats_tab:
        if numeric:
            data = df[numeric]
            table = data.describe().T.rename(columns={"50%": "median", "25%": "Q1", "75%": "Q3"})
            modes = data.mode()
            table["mode"] = modes.iloc[0] if len(modes) else float("nan")
            st.dataframe(table, width="stretch")
        if categorical:
            rows = []
            for c in categorical:
                counts = df[c].value_counts()
                rows.append({"Column": c, "Unique": df[c].nunique(),
                             "Most frequent": str(counts.index[0]) if len(counts) else "-",
                             "Frequency": int(counts.iloc[0]) if len(counts) else 0})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            chosen = st.selectbox("Frequency distribution", categorical)
            st.dataframe(frequencies(df[chosen]), hide_index=True, width="stretch")
    with chart_tab:
        _charts(df, numeric)


def _charts(df, numeric):
    kind = st.selectbox("Chart type", ["Correlation heatmap", "Histogram", "Box plot",
                                       "Scatter plot", "Violin plot", "Count plot", "Bar chart", "Pie chart"])
    if kind == "Correlation heatmap":
        columns = st.multiselect("Columns", numeric, default=numeric[:10])
        if len(columns) < 2:
            st.warning("Select at least two numerical columns.")
        else:
            show(heatmap(df, columns))
    elif kind in ("Histogram", "Box plot", "Scatter plot", "Violin plot"):
        if not numeric:
            st.warning("This chart needs a numerical column.")
            return
        x = st.selectbox("Column", numeric)
        if kind == "Histogram":
            show(px.histogram(df, x=x, color_discrete_sequence=COLORS))
        elif kind == "Violin plot":
            show(px.violin(df, y=x, box=True, color_discrete_sequence=COLORS))
        elif kind == "Box plot":
            show(px.box(df, y=x, color_discrete_sequence=COLORS))
        else:
            y = st.selectbox("Y axis", numeric, index=min(1, len(numeric) - 1))
            show(px.scatter(df, x=x, y=y, color_discrete_sequence=COLORS))
    else:
        column = st.selectbox("Column", df.columns)
        data = frequencies(df[column])
        if kind == "Pie chart":
            show(px.pie(data, names="Value", values="Count"))
        elif kind == "Count plot":
            show(px.bar(data, x="Value", y="Count", color_discrete_sequence=COLORS))
        else:
            group = st.selectbox("Average of", numeric) if numeric else None
            if group is None:
                show(px.bar(data, x="Value", y="Count"))
            else:
                means = df.groupby(df[column].astype(str))[group].mean().head(15)
                show(px.bar(x=means.index, y=means.values, labels={"x": column, "y": f"Mean {group}"}))


def _grid(figures):
    """Show figures two per row."""
    for i, figure in enumerate(figures):
        if i % 2 == 0:
            columns = st.columns(2)
        show(figure, columns[i % 2])


def _dashboard(df, numeric, categorical):
    missing = df.isna().sum()
    overview = [px.pie(names=["Numerical", "Categorical"], values=[len(numeric), len(categorical)],
                       hole=0.6, title="Column types")]
    if missing.sum():
        overview.append(px.bar(x=missing[missing > 0].index.astype(str), y=missing[missing > 0],
                               title="Missing values", labels={"x": "Column", "y": "Count"}))
    _grid(overview)

    color = st.selectbox("Compare groups by (often the target)",
                         ["None"] + [c for c in df.columns if df[c].nunique() <= 8])
    color = None if color == "None" else color
    options = dict(color=color, color_discrete_sequence=COLORS)
    picked = st.multiselect("Numerical columns to plot", numeric, default=numeric[:4])
    if picked:
        st.markdown("#### Distributions")
        _grid([px.histogram(df, x=c, title=str(c), marginal="box", **options) for c in picked])
        st.markdown("#### Spread and outliers")
        _grid([px.violin(df, y=c, x=color, box=True, title=str(c), **options) for c in picked])
    if len(numeric) > 1:
        st.markdown("#### Relationships")
        show(heatmap(df, numeric[:15]))
        if len(picked) > 1:
            matrix = px.scatter_matrix(df, dimensions=picked[:4], opacity=0.6, **options)
            matrix.update_traces(diagonal_visible=False)
            matrix.update_layout(height=650)
            show(matrix)
    groups = [c for c in categorical if df[c].nunique() <= 20][:6]
    if groups:
        st.markdown("#### Categories")
        _grid([px.bar(frequencies(df[c]), x="Value", y="Count", title=str(c),
                      color="Value", color_discrete_sequence=COLORS) for c in groups])

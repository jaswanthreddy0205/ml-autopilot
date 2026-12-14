"""Plotly chart builders."""
import plotly.express as px
import streamlit as st

COLORS = ["#22D3EE", "#8B5CF6", "#34D399", "#FBBF24", "#F472B6", "#60A5FA"]


def show(fig, target=st):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", colorway=COLORS,
                      margin=dict(l=10, r=10, t=45, b=10))
    # A unique key lets the same chart appear in two places
    st.session_state.chart_count = st.session_state.get("chart_count", 0) + 1
    target.plotly_chart(fig, width="stretch", theme=None,
                        key=f"chart{st.session_state.chart_count}")


def heatmap(df, columns):
    return px.imshow(df[columns].corr(), zmin=-1, zmax=1, aspect="auto",
                     color_continuous_scale="RdBu_r", text_auto=".2f" if len(columns) <= 12 else False)


def frequencies(series, top=15):
    counts = series.astype("object").fillna("Missing").astype(str).value_counts().head(top)
    return counts.rename_axis("Value").reset_index(name="Count")

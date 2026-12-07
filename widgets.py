from collections.abc import Sequence

import streamlit as st


Metric = tuple[str, str, str | None]


def render_metrics(metrics: Sequence[Metric]) -> None:
    """Render a compact, responsive row of Streamlit metrics."""
    columns = st.columns(len(metrics))
    for column, (label, value, help_text) in zip(columns, metrics):
        column.metric(label, value, help=help_text)
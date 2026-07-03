"""Shared Streamlit UI helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from hai_audit import config

PALETTE = ["#365C8D", "#2F855A", "#C05621", "#6B46C1", "#B83280", "#2C7A7B"]


def configure_page(title: str) -> None:
    """Configure page metadata and consistent top disclosure."""
    st.set_page_config(page_title=title, page_icon="HAI", layout="wide")
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.4rem; padding-bottom: 2.5rem;}
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #d9e2ec;
            border-radius: 8px;
            padding: 0.75rem 0.85rem;
        }
        .disclosure {
            border-left: 5px solid #365C8D;
            background: #edf4fb;
            padding: 0.85rem 1rem;
            border-radius: 6px;
            margin-bottom: 1rem;
        }
        .note {
            color: #475569;
            font-size: 0.92rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div class='disclosure'><strong>Disclosure.</strong> {config.DISCLOSURE}</div>",
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_json(path: str) -> dict[str, object]:
    return json.loads(Path(path).read_text())


def artifact_csv(relative: str) -> pd.DataFrame:
    return load_csv(str(config.ROOT / relative))


def artifact_json(relative: str) -> dict[str, object]:
    return load_json(str(config.ROOT / relative))


def sidebar_controls() -> dict[str, object]:
    """Return common sidebar controls."""
    st.sidebar.header("Audit Controls")
    model_version = st.sidebar.selectbox(
        "Model version",
        config.MODEL_VERSIONS,
        format_func=lambda value: "V1 baseline" if value == config.MODEL_V1 else "V2 mitigated",
    )
    decision_mode = st.sidebar.selectbox(
        "Decision mode",
        ["model_only", "ai_assisted", "human_only"],
        format_func=lambda value: value.replace("_", " ").title(),
    )
    protected_attribute = st.sidebar.selectbox(
        "Protected/audit attribute",
        config.PROTECTED_ATTRIBUTES + [config.INTERSECTION_ATTRIBUTE],
        index=1,
    )
    threshold = st.sidebar.slider("Model threshold", 0.20, 0.80, config.DEFAULT_THRESHOLD, 0.05)
    st.sidebar.caption(
        f"Support warning: n<{config.MIN_GROUP_N} or positives<{config.MIN_POSITIVE_OUTCOMES}."
    )
    return {
        "model_version": model_version,
        "decision_mode": decision_mode,
        "protected_attribute": protected_attribute,
        "threshold": threshold,
    }


def pct(value: float, digits: int = 1) -> str:
    if pd.isna(value):
        return "NA"
    return f"{100 * value:.{digits}f}%"


def dec(value: float, digits: int = 3) -> str:
    if pd.isna(value):
        return "NA"
    return f"{value:.{digits}f}"


def status_label(status: str) -> str:
    labels = {
        "warn": "Observed issue",
        "fail": "Observed issue",
        "uncertain": "Uncertain",
        "within_configured_range": "Within configured range",
        "pass": "Within configured range",
    }
    return labels.get(status, status.replace("_", " ").title())


def download_dataframe(df: pd.DataFrame, label: str, filename: str) -> None:
    st.download_button(
        label,
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
    )


def bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    color: str | None,
    title: str,
    labels: dict[str, str],
):
    fig = px.bar(
        df, x=x, y=y, color=color, color_discrete_sequence=PALETTE, title=title, labels=labels
    )
    fig.update_layout(legend_title_text="", margin=dict(l=20, r=20, t=60, b=40))
    return fig


def line_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    color: str | None,
    title: str,
    labels: dict[str, str],
):
    fig = px.line(
        df,
        x=x,
        y=y,
        color=color,
        markers=True,
        color_discrete_sequence=PALETTE,
        title=title,
        labels=labels,
    )
    fig.update_layout(legend_title_text="", margin=dict(l=20, r=20, t=60, b=40))
    return fig


def method_note(text: str) -> None:
    st.markdown(
        f"<p class='note'><strong>Source/method note:</strong> {text}</p>", unsafe_allow_html=True
    )

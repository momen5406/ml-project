"""Unified Streamlit GUI entry point for Numerical, Text, and Image ML models."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import streamlit as st

GUI_DIR = Path(__file__).resolve().parent
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

from modules.image import render_image_section
from modules.numerical import render_numerical_section
from modules.text import render_text_section

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

st.set_page_config(
    page_title="Machine Learning Project",
    layout="centered",
    initial_sidebar_state="collapsed",
)

DARK_THEME_CSS = """
<style>
    :root {
        --bg-primary: #0f172a;
        --bg-surface: #1e293b;
        --bg-elevated: #263349;
        --border-subtle: #334155;
        --text-primary: #f1f5f9;
        --text-secondary: #94a3b8;
        --accent-blue: #3b82f6;
        --accent-blue-hover: #2563eb;
    }

    .stApp {
        background-color: var(--bg-primary);
        color: var(--text-primary);
    }

    header[data-testid="stHeader"] {
        background-color: var(--bg-primary);
    }

    [data-testid="stSidebar"] {
        display: none;
    }

    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        max-width: 920px;
    }

    h1, h2, h3 {
        color: var(--text-primary);
        letter-spacing: -0.015em;
    }

    .app-subtitle {
        color: var(--text-secondary);
        font-size: 0.96rem;
        margin-top: -0.35rem;
        margin-bottom: 1.4rem;
    }

    /* Top model selector styled as clean segmented tabs */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
        background-color: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        padding: 0.4rem;
    }

    div[data-testid="stRadio"] > div[role="radiogroup"] > label {
        flex: 1 1 0;
        justify-content: center;
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 7px;
        padding: 0.55rem 0.85rem;
        margin: 0 !important;
        cursor: pointer;
        color: var(--text-secondary);
        font-weight: 500;
        text-align: center;
    }

    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
        background-color: var(--accent-blue);
        color: #ffffff;
        border-color: var(--accent-blue);
    }

    div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {
        display: none;
    }

    /* Form & input surfaces */
    div[data-testid="stForm"] {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        padding: 1.35rem 1.4rem 1.2rem 1.4rem;
    }

    .stTextArea textarea,
    .stNumberInput input,
    div[data-baseweb="select"] > div {
        background-color: var(--bg-primary) !important;
        color: var(--text-primary) !important;
        border-color: var(--border-subtle) !important;
        border-radius: 7px !important;
    }

    div[data-testid="stFileUploader"] section {
        background-color: var(--bg-surface);
        border: 1px dashed var(--border-subtle);
        border-radius: 10px;
    }

    /* Buttons */
    .stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        border-radius: 7px;
        font-weight: 500;
        border: 1px solid var(--border-subtle);
    }

    .stButton > button[kind="primary"],
    div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
        background-color: var(--accent-blue);
        border-color: var(--accent-blue);
        color: #ffffff;
    }

    .stButton > button[kind="primary"]:hover,
    div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
        background-color: var(--accent-blue-hover);
        border-color: var(--accent-blue-hover);
    }

    /* Minimal result presentation card */
    .result-card {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-left: 4px solid var(--accent-blue);
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
        margin-top: 1rem;
    }

    .result-label {
        color: var(--text-secondary);
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }

    .result-value {
        color: var(--text-primary);
        font-size: 1.85rem;
        font-weight: 700;
        line-height: 1.2;
        margin-bottom: 0;
    }

    .result-pair {
        display: flex;
        flex-wrap: wrap;
        gap: 2.5rem;
    }

    hr {
        border-color: var(--border-subtle);
    }
</style>
"""

MODEL_OPTIONS: tuple[str, ...] = (
    "Numerical — Car Price Prediction",
    "Text — IMDB Sentiment Analysis",
    "Image — Fruits 360 Classification",
)


def main() -> None:
    """Render top navigation and route to the selected prediction module."""
    st.markdown(DARK_THEME_CSS, unsafe_allow_html=True)

    st.title("Machine Learning Project")
    st.markdown(
        '<p class="app-subtitle">Select a model below and provide input to generate a prediction.</p>',
        unsafe_allow_html=True,
    )

    selected_model = st.radio(
        "Select Model",
        options=MODEL_OPTIONS,
        horizontal=True,
        label_visibility="collapsed",
        key="top_model_selector",
    )

    st.divider()

    if selected_model == "Numerical — Car Price Prediction":
        render_numerical_section()
    elif selected_model == "Text — IMDB Sentiment Analysis":
        render_text_section()
    elif selected_model == "Image — Fruits 360 Classification":
        render_image_section()


if __name__ == "__main__":
    main()
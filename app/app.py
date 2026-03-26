"""
Main Streamlit application — Insurance Review NLP Platform
Run with: streamlit run app/app.py
"""

import streamlit as st

st.set_page_config(
    page_title="Insurance Review NLP",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Insurance Review NLP Platform")
st.markdown(
    """
    Welcome to the **Insurance Review NLP Platform** — a suite of tools for analysing
    French insurance customer reviews.

    Use the **sidebar** to navigate between modules:

    | Page | Description |
    |------|-------------|
    | **Prediction** | Predict star rating & topic of any review |
    | **Insurer Analysis** | Metrics, summaries, and comparisons per insurer |
    | **Search** | Keyword + semantic search over 34 000+ reviews |
    | **RAG / QA** | Ask questions and get answers grounded in the reviews |
    """
)

st.divider()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Reviews", "34 435")
col2.metric("Insurers", "56")
col3.metric("Products", "13")
col4.metric("Avg Rating", "3.27 ★")

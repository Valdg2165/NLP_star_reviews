"""
Page 1 — Prediction
Predict star rating (1-5) and topic category from a user-submitted review.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="Prediction", page_icon="⭐", layout="wide")
st.title("⭐ Review Prediction")
st.markdown("Enter a review text and the model will predict the star rating and topic category.")

# ─── Model loading (cached) ────────────────────────────────────────────────────

@st.cache_resource
def load_models():
    models = {}
    base = os.path.join(os.path.dirname(__file__), "..", "..", "models")

    # TF-IDF + LR for star prediction
    lr_path = os.path.join(base, "lr_tfidf.pkl")
    if os.path.exists(lr_path):
        models["lr_stars"] = joblib.load(lr_path)

    # TF-IDF + LR for sentiment
    sent_path = os.path.join(base, "sentiment_lr.pkl")
    if os.path.exists(sent_path):
        models["lr_sentiment"] = joblib.load(sent_path)

    # SBERT + LR (stars)
    sbert_lr_path = os.path.join(base, "sbert_lr_clf.pkl")
    if os.path.exists(sbert_lr_path):
        models["sbert_lr"] = joblib.load(sbert_lr_path)
        from sentence_transformers import SentenceTransformer
        models["sbert"] = SentenceTransformer("all-MiniLM-L6-v2")

    return models


def zero_shot_category(text: str) -> tuple[str, float]:
    """Use HuggingFace zero-shot classification."""
    from transformers import pipeline
    categories = [
        "Pricing", "Coverage", "Customer Service",
        "Claims Processing", "Enrollment", "Cancellation", "General Feedback",
    ]
    clf = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    result = clf(text[:512], categories, multi_label=False)
    return result["labels"][0], result["scores"][0]


def keyword_category(text: str) -> str:
    """Fast keyword-based category heuristic."""
    from src.data_loader import get_category_mapping
    keywords = get_category_mapping()
    text_lower = text.lower()
    scores = {cat: sum(kw in text_lower for kw in kws) for cat, kws in keywords.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "General Feedback"


def lime_explain(model, text: str):
    """Return LIME feature importances."""
    try:
        from lime.lime_text import LimeTextExplainer
        explainer = LimeTextExplainer(class_names=["1★","2★","3★","4★","5★"])
        exp = explainer.explain_instance(text, model.predict_proba, num_features=10, num_samples=300)
        return exp.as_list()
    except Exception as e:
        return []


# ─── UI ────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Settings")
    model_choice = st.selectbox(
        "Star prediction model",
        ["TF-IDF + Logistic Regression", "Sentence-BERT + LR"],
    )
    use_zeroshot = st.checkbox("Use zero-shot for category (slow, ~10s)", value=False)
    show_explain = st.checkbox("Show LIME explanation", value=True)

models = load_models()

text_input = st.text_area(
    "Review text (English or French)",
    height=150,
    placeholder="e.g. The customer service was excellent and the price was very fair. I recommend this insurer.",
)

if st.button("Predict", type="primary"):
    if not text_input.strip():
        st.warning("Please enter a review.")
    else:
        with st.spinner("Analysing..."):

            # ── Star prediction ──────────────────────────────────────
            stars_pred = None
            proba = None

            if model_choice == "TF-IDF + Logistic Regression" and "lr_stars" in models:
                proba = models["lr_stars"].predict_proba([text_input])[0]
                stars_pred = int(proba.argmax()) + 1

            elif model_choice == "Sentence-BERT + LR" and "sbert_lr" in models:
                vec = models["sbert"].encode([text_input])
                proba = models["sbert_lr"].predict_proba(vec)[0]
                stars_pred = int(proba.argmax()) + 1

            # ── Sentiment ────────────────────────────────────────────
            sentiment = None
            if "lr_sentiment" in models:
                from src.preprocessing import full_preprocess
                clean = full_preprocess(text_input)
                s_pred = models["lr_sentiment"].predict([clean])[0]
                sentiment = ["negative", "neutral", "positive"][s_pred]

            # ── Category ─────────────────────────────────────────────
            if use_zeroshot:
                category, cat_score = zero_shot_category(text_input)
            else:
                category = keyword_category(text_input)
                cat_score = None

        # ── Results display ─────────────────────────────────────────
        col1, col2, col3 = st.columns(3)

        if stars_pred:
            col1.metric("Predicted Stars", f"{'★' * stars_pred}{'☆' * (5 - stars_pred)}", f"{stars_pred} / 5")

        if sentiment:
            sentiment_emoji = {"negative": "😠", "neutral": "😐", "positive": "😊"}[sentiment]
            col2.metric("Sentiment", f"{sentiment_emoji} {sentiment.capitalize()}")

        cat_label = f"{category}" + (f" ({cat_score:.0%})" if cat_score else "")
        col3.metric("Topic Category", cat_label)

        # ── Probability bar chart ─────────────────────────────────
        if proba is not None:
            import plotly.graph_objects as go
            fig = go.Figure(go.Bar(
                x=[f"{i+1} ★" for i in range(5)],
                y=proba,
                marker_color=["#e74c3c","#e67e22","#f1c40f","#2ecc71","#27ae60"],
                text=[f"{p:.1%}" for p in proba],
                textposition="auto",
            ))
            fig.update_layout(
                title="Predicted Star Rating Probabilities",
                yaxis_title="Probability",
                yaxis_range=[0, 1],
                height=300,
            )
            st.plotly_chart(fig, use_container_width=True)

        # ── LIME explanation ──────────────────────────────────────
        if show_explain and "lr_stars" in models:
            st.subheader("Explanation (LIME)")
            st.info("Words that influenced the prediction most:")
            with st.spinner("Computing explanation..."):
                lime_feats = lime_explain(models["lr_stars"], text_input)

            if lime_feats:
                import plotly.express as px
                import pandas as pd
                lime_df = pd.DataFrame(lime_feats, columns=["word", "importance"])
                lime_df = lime_df.sort_values("importance")
                colors = ["#e74c3c" if v < 0 else "#2ecc71" for v in lime_df["importance"]]
                fig2 = px.bar(
                    lime_df, x="importance", y="word", orientation="h",
                    title="LIME Feature Importance",
                    color="importance",
                    color_continuous_scale=["#e74c3c", "#ffffff", "#2ecc71"],
                    color_continuous_midpoint=0,
                )
                fig2.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.warning("LIME explanation not available (model needs predict_proba).")

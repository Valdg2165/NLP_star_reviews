"""
Page 2 — Insurer Analysis
Summary statistics, topic breakdown, and AI-generated insurer summaries.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Insurer Analysis", page_icon="🏢", layout="wide")
st.title("🏢 Insurer Analysis")

# ─── Data loading ──────────────────────────────────────────────────────────────

@st.cache_data
def load_data():
    path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "reviews_full.parquet")
    if not os.path.exists(path):
        st.error("Processed data not found. Please run notebook 01_exploration_cleaning first.")
        st.stop()
    df = pd.read_parquet(path)
    df["note"] = pd.to_numeric(df["note"], errors="coerce")
    df = df.dropna(subset=["note"])
    if "category" not in df.columns:
        df["category"] = "General Feedback"
    if "date_publication" in df.columns:
        df["date_publication"] = pd.to_datetime(df["date_publication"], errors="coerce")
        df["year"] = df["date_publication"].dt.year
    return df


df = load_data()

# ─── Sidebar filters ──────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Filters")
    insurers = sorted(df["assureur"].dropna().unique())
    selected_insurer = st.selectbox("Insurer", ["All"] + insurers)
    products = sorted(df["produit"].dropna().unique())
    selected_product = st.multiselect("Product", products, default=[])
    min_reviews = st.slider("Min reviews to display", 10, 200, 30)

# Filter
fdf = df.copy()
if selected_insurer != "All":
    fdf = fdf[fdf["assureur"] == selected_insurer]
if selected_product:
    fdf = fdf[fdf["produit"].isin(selected_product)]

# ─── Overview Metrics ─────────────────────────────────────────────────────────

col1, col2, col3, col4 = st.columns(4)
col1.metric("Reviews", f"{len(fdf):,}")
col2.metric("Avg Rating", f"{fdf['note'].mean():.2f} ★")
col3.metric("% 5-star", f"{(fdf['note'] == 5).mean():.1%}")
col4.metric("% 1-star", f"{(fdf['note'] == 1).mean():.1%}")

st.divider()

# ─── Tab layout ───────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "By Category", "Trends", "AI Summary"])

# ── Tab 1: Overview ───────────────────────────────────────────────────────────
with tab1:
    if selected_insurer == "All":
        # Top insurers
        insurer_stats = (
            df.groupby("assureur")["note"]
            .agg(count="count", mean="mean")
            .query("count >= @min_reviews")
            .sort_values("count", ascending=False)
            .head(20)
        )

        col_a, col_b = st.columns(2)
        with col_a:
            fig1 = px.bar(
                insurer_stats.reset_index(),
                x="assureur", y="count",
                title="Top 20 Insurers — Review Count",
                color="count", color_continuous_scale="Blues",
            )
            fig1.update_xaxes(tickangle=30)
            st.plotly_chart(fig1, use_container_width=True)

        with col_b:
            fig2 = px.bar(
                insurer_stats.reset_index().sort_values("mean"),
                x="assureur", y="mean",
                title="Top 20 Insurers — Average Rating",
                color="mean",
                color_continuous_scale="RdYlGn",
                range_color=[1, 5],
            )
            fig2.add_hline(y=df["note"].mean(), line_dash="dash", line_color="red",
                           annotation_text=f"Global avg {df['note'].mean():.2f}")
            fig2.update_xaxes(tickangle=30)
            st.plotly_chart(fig2, use_container_width=True)

    else:
        # Single insurer detail
        col_a, col_b = st.columns(2)
        with col_a:
            star_dist = fdf["note"].value_counts().sort_index()
            fig = px.bar(
                x=star_dist.index.astype(int),
                y=star_dist.values,
                labels={"x": "Stars", "y": "Count"},
                title=f"{selected_insurer} — Rating Distribution",
                color=star_dist.index.astype(int),
                color_continuous_scale="RdYlGn",
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            if "produit" in fdf.columns:
                prod_avg = fdf.groupby("produit")["note"].agg(["mean", "count"]).reset_index()
                prod_avg.columns = ["product", "avg_rating", "count"]
                fig2 = px.scatter(
                    prod_avg, x="avg_rating", y="product", size="count",
                    title=f"{selected_insurer} — Rating by Product",
                    color="avg_rating", color_continuous_scale="RdYlGn",
                    range_color=[1, 5],
                )
                st.plotly_chart(fig2, use_container_width=True)

    # Rating distribution overall
    fig_hist = px.histogram(
        fdf, x="note", nbins=5,
        title="Star Rating Distribution",
        color_discrete_sequence=["#3498db"],
        category_orders={"note": [1, 2, 3, 4, 5]},
    )
    st.plotly_chart(fig_hist, use_container_width=True)


# ── Tab 2: By Category ────────────────────────────────────────────────────────
with tab2:
    if "category" in fdf.columns:
        cat_avg = fdf.groupby("category")["note"].agg(["mean", "count"]).reset_index()
        cat_avg.columns = ["category", "avg_rating", "count"]
        cat_avg = cat_avg.sort_values("avg_rating")

        fig3 = px.bar(
            cat_avg, x="avg_rating", y="category", orientation="h",
            color="avg_rating", color_continuous_scale="RdYlGn", range_color=[1, 5],
            text=cat_avg["avg_rating"].round(2).astype(str) + " ★",
            title="Average Rating per Topic Category",
        )
        fig3.update_traces(textposition="outside")
        st.plotly_chart(fig3, use_container_width=True)

        # Heatmap: insurer × category (top 10 insurers)
        if selected_insurer == "All":
            top_ins = df.groupby("assureur")["note"].count().nlargest(10).index
            heat_df = (
                df[df["assureur"].isin(top_ins)]
                .groupby(["assureur", "category"])["note"]
                .mean()
                .unstack(fill_value=np.nan)
            )
            fig4 = px.imshow(
                heat_df, color_continuous_scale="RdYlGn",
                zmin=1, zmax=5,
                title="Avg Rating: Insurer × Category",
                aspect="auto",
            )
            st.plotly_chart(fig4, use_container_width=True)
    else:
        st.info("Run notebook 02_topic_modeling to add category labels.")


# ── Tab 3: Trends ─────────────────────────────────────────────────────────────
with tab3:
    if "year" in fdf.columns:
        yearly = (
            fdf.dropna(subset=["year"])
            .groupby("year")["note"]
            .agg(["mean", "count"])
            .reset_index()
        )
        yearly.columns = ["year", "avg_rating", "count"]

        col_a, col_b = st.columns(2)
        with col_a:
            fig5 = px.line(
                yearly, x="year", y="avg_rating",
                markers=True, title="Average Rating Over Time",
                color_discrete_sequence=["#3498db"],
            )
            fig5.update_yaxes(range=[1, 5])
            st.plotly_chart(fig5, use_container_width=True)

        with col_b:
            fig6 = px.bar(yearly, x="year", y="count", title="Review Volume Over Time",
                          color_discrete_sequence=["#9b59b6"])
            st.plotly_chart(fig6, use_container_width=True)
    else:
        st.info("Date column not available.")


# ── Tab 4: AI Summary ─────────────────────────────────────────────────────────
with tab4:
    st.markdown("Generate a concise NLP summary for any insurer using recent reviews.")

    insurer_for_summary = st.selectbox("Select insurer to summarise", insurers, key="sum_insurer")
    n_reviews = st.slider("Number of reviews to include", 10, 100, 30)
    method = st.radio("Summarisation method", ["Extractive (TF-IDF)", "Abstractive (T5)"])

    if st.button("Generate Summary"):
        sub = df[df["assureur"] == insurer_for_summary].dropna(subset=["avis_en"])
        sub = sub.sample(min(n_reviews, len(sub)), random_state=42)
        combined_text = " ".join(sub["avis_en"].tolist())

        with st.spinner("Generating summary..."):

            if method == "Extractive (TF-IDF)":
                from sklearn.feature_extraction.text import TfidfVectorizer
                import heapq, re, nltk
                nltk.download("punkt", quiet=True)
                from nltk.tokenize import sent_tokenize

                sentences = sent_tokenize(combined_text)[:200]
                if len(sentences) < 3:
                    st.warning("Not enough text to summarise.")
                else:
                    tv = TfidfVectorizer(stop_words="english")
                    tfidf_matrix = tv.fit_transform(sentences)
                    scores = tfidf_matrix.sum(axis=1).A1
                    top_idx = heapq.nlargest(5, range(len(scores)), key=lambda i: scores[i])
                    summary = " ".join([sentences[i] for i in sorted(top_idx)])
                    st.success("Extractive Summary:")
                    st.write(summary)

            else:  # Abstractive T5
                try:
                    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
                    import torch
                    model_name = "google/flan-t5-base"
                    tok = AutoTokenizer.from_pretrained(model_name)
                    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_name)
                    prompt = f"Summarize these customer insurance reviews in 3 sentences: {combined_text[:1500]}"
                    inputs = tok(prompt, return_tensors="pt", max_length=512, truncation=True)
                    with torch.no_grad():
                        outputs = mdl.generate(**inputs, max_new_tokens=150, do_sample=False)
                    result = tok.decode(outputs[0], skip_special_tokens=True)
                    st.success("Abstractive Summary (Flan-T5):")
                    st.write(result)
                except Exception as e:
                    st.error(f"Error: {e}")

        # Always show key metrics alongside
        st.divider()
        ins_data = df[df["assureur"] == insurer_for_summary]
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Reviews", len(ins_data))
        c2.metric("Avg Rating", f"{ins_data['note'].mean():.2f} ★")
        if "category" in ins_data.columns:
            best_cat = ins_data.groupby("category")["note"].mean().idxmax()
            worst_cat = ins_data.groupby("category")["note"].mean().idxmin()
            c3.metric("Best Category", best_cat)
            st.caption(f"Worst category: {worst_cat}")

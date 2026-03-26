"""
Page 3 — Information Retrieval & Semantic Search
Keyword search + SBERT semantic search over the review corpus.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="Search", page_icon="🔍", layout="wide")
st.title("🔍 Review Search")
st.markdown("Search across 34 000+ insurance reviews using keyword filters or semantic similarity.")

# ─── Data ─────────────────────────────────────────────────────────────────────

@st.cache_data
def load_data():
    path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "reviews_full.parquet")
    if not os.path.exists(path):
        st.error("Processed data not found. Run notebook 01 first.")
        st.stop()
    df = pd.read_parquet(path)
    df["note"] = pd.to_numeric(df["note"], errors="coerce")
    return df.dropna(subset=["avis_en"])


@st.cache_resource
def load_semantic_index():
    """Load FAISS index and SBERT model for semantic search."""
    import faiss
    from sentence_transformers import SentenceTransformer

    base = os.path.join(os.path.dirname(__file__), "..", "..", "models")
    index_path = os.path.join(base, "faiss_sbert.index")
    meta_path = os.path.join(base, "sbert_sample_meta.parquet")

    if not os.path.exists(index_path):
        return None, None, None

    index = faiss.read_index(index_path)
    meta = pd.read_parquet(meta_path)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return index, meta, model


df = load_data()
index, meta, sbert = load_semantic_index()

# ─── Sidebar filters ─────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Filters")
    insurers = ["All"] + sorted(df["assureur"].dropna().unique())
    selected_insurer = st.selectbox("Insurer", insurers)
    products = ["All"] + sorted(df["produit"].dropna().unique())
    selected_product = st.selectbox("Product", products)
    star_filter = st.multiselect("Star rating", [1, 2, 3, 4, 5], default=[])
    max_results = st.slider("Max results", 5, 50, 10)

# Pre-filter dataframe
fdf = df.copy()
if selected_insurer != "All":
    fdf = fdf[fdf["assureur"] == selected_insurer]
if selected_product != "All":
    fdf = fdf[fdf["produit"] == selected_product]
if star_filter:
    fdf = fdf[fdf["note"].isin(star_filter)]

# ─── Search tabs ──────────────────────────────────────────────────────────────

tab1, tab2 = st.tabs(["Keyword Search", "Semantic Search"])

# ── Keyword search ────────────────────────────────────────────────────────────
with tab1:
    query = st.text_input("Search keyword(s)", placeholder="e.g. reimbursement delay")

    if st.button("Search", key="kw_search"):
        if not query.strip():
            st.warning("Enter at least one keyword.")
        else:
            keywords = [k.strip().lower() for k in query.split() if k.strip()]

            def keyword_match(text):
                t = str(text).lower()
                return all(k in t for k in keywords)

            matches = fdf[fdf["avis_en"].apply(keyword_match)].head(max_results)

            st.markdown(f"**{len(matches)} result(s)** for `{query}`")
            if matches.empty:
                st.info("No results found. Try broader keywords.")
            else:
                for _, row in matches.iterrows():
                    stars = int(row["note"]) if not np.isnan(row["note"]) else "?"
                    star_str = "★" * stars + "☆" * (5 - stars) if isinstance(stars, int) else "?"
                    insurer = row.get("assureur", "Unknown")
                    product = row.get("produit", "")
                    text = str(row["avis_en"])

                    # Highlight keywords
                    for kw in keywords:
                        text = text.replace(kw, f"**{kw}**")
                        text = text.replace(kw.capitalize(), f"**{kw.capitalize()}**")

                    with st.expander(f"{star_str}  |  {insurer}  |  {product}"):
                        st.markdown(text[:600] + ("..." if len(row["avis_en"]) > 600 else ""))


# ── Semantic search ────────────────────────────────────────────────────────────
with tab2:
    if index is None:
        st.warning(
            "Semantic index not found. Run notebook 03_embeddings to build the FAISS index first."
        )
    else:
        sem_query = st.text_input(
            "Semantic query",
            placeholder="e.g. rude customer service and long wait times",
            key="sem_query",
        )
        top_k = st.slider("Number of results", 3, 20, 5, key="sem_k")

        if st.button("Search", key="sem_search"):
            if not sem_query.strip():
                st.warning("Enter a query.")
            else:
                with st.spinner("Encoding query..."):
                    qvec = sbert.encode([sem_query])
                    qvec = qvec / np.linalg.norm(qvec)
                    scores, indices = index.search(qvec.astype("float32"), top_k)

                st.markdown(f"**Top {top_k} semantically similar reviews:**")
                for score, idx in zip(scores[0], indices[0]):
                    if idx < len(meta):
                        row = meta.iloc[idx]
                        stars = int(row["note"]) if not np.isnan(row["note"]) else "?"
                        star_str = "★" * stars + "☆" * (5 - stars) if isinstance(stars, int) else "?"
                        insurer = row.get("assureur", "Unknown")
                        review_text = str(row.get("avis_en", ""))

                        with st.expander(f"{star_str}  |  {insurer}  —  similarity: {score:.3f}"):
                            st.write(review_text[:600])

        # ── Similar review finder
        st.divider()
        st.subheader("Find similar reviews to a given one")
        example_text = st.text_area("Paste a review to find similar ones:", height=100, key="sim_review")
        if st.button("Find Similar", key="find_sim"):
            if example_text.strip():
                with st.spinner("Searching..."):
                    qvec = sbert.encode([example_text])
                    qvec = qvec / np.linalg.norm(qvec)
                    scores, indices = index.search(qvec.astype("float32"), 6)

                for score, idx in zip(scores[0][1:], indices[0][1:]):  # skip self
                    if idx < len(meta):
                        row = meta.iloc[idx]
                        stars = int(row["note"]) if not np.isnan(row["note"]) else "?"
                        star_str = "★" * stars + "☆" * (5 - stars) if isinstance(stars, int) else "?"
                        with st.expander(f"{star_str}  |  {row.get('assureur','')}  —  {score:.3f}"):
                            st.write(str(row.get("avis_en", ""))[:500])

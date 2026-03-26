"""
Page 4 — RAG & Question Answering
Retrieval-Augmented Generation over insurance reviews.
Uses FAISS + Sentence-BERT retrieval + an LLM (local or API) for answer generation.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import streamlit as st
import numpy as np
import pandas as pd

st.set_page_config(page_title="RAG / QA", page_icon="🤖", layout="wide")
st.title("🤖 RAG — Question Answering over Reviews")
st.markdown(
    "Ask any question about insurance reviews. "
    "The system retrieves the most relevant reviews and generates a grounded answer."
)

# ─── Load resources ───────────────────────────────────────────────────────────

@st.cache_resource
def load_rag_components():
    import faiss
    from sentence_transformers import SentenceTransformer

    base = os.path.join(os.path.dirname(__file__), "..", "..", "models")
    data_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "reviews_full.parquet")
    index_path = os.path.join(base, "faiss_sbert.index")
    meta_path = os.path.join(base, "sbert_sample_meta.parquet")

    df = pd.read_parquet(data_path) if os.path.exists(data_path) else None

    if not os.path.exists(index_path):
        return None, None, None, df

    index = faiss.read_index(index_path)
    meta = pd.read_parquet(meta_path)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return index, meta, model, df


index, meta, sbert, df = load_rag_components()


def retrieve_context(query: str, top_k: int = 8) -> list[dict]:
    """Retrieve top_k most relevant reviews for the query."""
    if index is None or sbert is None:
        return []
    qvec = sbert.encode([query])
    qvec = qvec / np.linalg.norm(qvec)
    scores, indices = index.search(qvec.astype("float32"), top_k)
    docs = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < len(meta):
            row = meta.iloc[idx]
            docs.append({
                "text": str(row.get("avis_en", ""))[:400],
                "stars": row.get("note"),
                "insurer": row.get("assureur", ""),
                "score": float(score),
            })
    return docs


def build_prompt(question: str, docs: list[dict]) -> str:
    """Build a RAG prompt from retrieved documents."""
    context_parts = []
    for i, doc in enumerate(docs, 1):
        context_parts.append(
            f"[Review {i} | {doc['insurer']} | {doc['stars']}★]\n{doc['text']}"
        )
    context = "\n\n".join(context_parts)

    return f"""You are an expert insurance analyst. Answer the following question based ONLY on the provided insurance customer reviews. Be concise, factual, and cite specific reviews when relevant.

REVIEWS:
{context}

QUESTION: {question}

ANSWER:"""


def answer_with_openai(prompt: str, api_key: str) -> str:
    """Answer using OpenAI GPT-4."""
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are an expert insurance analyst."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=400,
        temperature=0.3,
    )
    return response.choices[0].message.content


def answer_with_hf(prompt: str) -> str:
    """Answer using a local HuggingFace model (flan-t5-base)."""
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    import torch
    model_name = "google/flan-t5-base"
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    inputs = tok(prompt[:1024], return_tensors="pt", max_length=512, truncation=True)
    with torch.no_grad():
        outputs = mdl.generate(**inputs, max_new_tokens=300, do_sample=False)
    return tok.decode(outputs[0], skip_special_tokens=True)


def answer_extractive(question: str, docs: list[dict]) -> str:
    """Simple extractive QA: return the most relevant sentence."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import re

    all_sentences = []
    for doc in docs:
        sents = re.split(r"[.!?]", doc["text"])
        all_sentences.extend([s.strip() for s in sents if len(s.strip()) > 20])

    if not all_sentences:
        return "No relevant information found."

    tv = TfidfVectorizer(stop_words="english")
    try:
        matrix = tv.fit_transform([question] + all_sentences)
        sims = cosine_similarity(matrix[0:1], matrix[1:])[0]
        best_idx = sims.argmax()
        return all_sentences[best_idx]
    except Exception:
        return all_sentences[0] if all_sentences else "No answer found."


# ─── UI ───────────────────────────────────────────────────────────────────────

if index is None:
    st.warning(
        "RAG index not built yet. Please run **notebook 03_embeddings** first to generate "
        "the FAISS index (`models/faiss_sbert.index`)."
    )
    st.stop()

with st.sidebar:
    st.header("Settings")
    answer_method = st.radio(
        "Answer generation method",
        ["Extractive (no API needed)", "Flan-T5 (local HuggingFace)", "OpenAI GPT-4 (API key required)"],
    )
    top_k = st.slider("Documents to retrieve", 3, 15, 8)
    openai_key = ""
    if "OpenAI" in answer_method:
        openai_key = st.text_input("OpenAI API key", type="password")
        st.caption("Key is never stored or logged.")

    st.divider()
    st.markdown("**Example questions:**")
    examples = [
        "Which insurers have the best customer service?",
        "What are common complaints about claims processing?",
        "How do customers rate pricing and value for money?",
        "What do people say about cancellation policies?",
        "Which insurer handles claims the fastest?",
    ]
    for ex in examples:
        if st.button(ex, key=f"ex_{ex[:15]}"):
            st.session_state["rag_question"] = ex

question = st.text_input(
    "Ask a question about the reviews:",
    value=st.session_state.get("rag_question", ""),
    placeholder="e.g. Which insurers have the most complaints about delays?",
    key="rag_question_input",
)

if st.button("Ask", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Retrieving relevant reviews..."):
            docs = retrieve_context(question, top_k=top_k)

        if not docs:
            st.error("Could not retrieve context. Check that the FAISS index is built.")
        else:
            with st.spinner("Generating answer..."):
                prompt = build_prompt(question, docs)

                try:
                    if "OpenAI" in answer_method:
                        if not openai_key:
                            st.error("Please enter your OpenAI API key.")
                            st.stop()
                        answer = answer_with_openai(prompt, openai_key)
                    elif "Flan-T5" in answer_method:
                        answer = answer_with_hf(prompt)
                    else:
                        answer = answer_extractive(question, docs)
                except Exception as e:
                    answer = f"Error generating answer: {e}"

            # Display answer
            st.subheader("Answer")
            st.success(answer)

            # Show retrieved context
            with st.expander(f"Retrieved context ({len(docs)} reviews)", expanded=False):
                for i, doc in enumerate(docs, 1):
                    stars = int(doc["stars"]) if doc["stars"] and not np.isnan(doc["stars"]) else "?"
                    star_str = "★" * stars + "☆" * (5 - stars) if isinstance(stars, int) else "?"
                    st.markdown(
                        f"**[{i}] {doc['insurer']} — {star_str}** (similarity: {doc['score']:.3f})"
                    )
                    st.write(doc["text"])
                    st.divider()

# ─── Batch QA: insurer-specific questions ────────────────────────────────────

st.divider()
st.subheader("Insurer-specific QA")
st.markdown("Select an insurer to get an AI-generated performance summary.")

if df is not None:
    insurers = sorted(df["assureur"].dropna().unique())
    sel_ins = st.selectbox("Insurer", insurers, key="qa_insurer")

    if st.button("Summarise insurer"):
        insurer_reviews = df[df["assureur"] == sel_ins]["avis_en"].dropna().sample(
            min(50, len(df[df["assureur"] == sel_ins])), random_state=42
        ).tolist()

        context = "\n".join([f"- {r[:200]}" for r in insurer_reviews[:20]])
        question_ins = f"What do customers generally think about {sel_ins}? What are the main strengths and weaknesses?"
        prompt_ins = f"""Based on these customer reviews about {sel_ins}, summarise the main strengths and weaknesses:

{context}

Summary:"""

        with st.spinner("Generating summary..."):
            try:
                if "OpenAI" in answer_method and openai_key:
                    summary = answer_with_openai(prompt_ins, openai_key)
                elif "Flan-T5" in answer_method:
                    summary = answer_with_hf(prompt_ins[:1024])
                else:
                    # Extractive fallback (TF-IDF, no model needed)
                    import heapq
                    import nltk
                    nltk.download("punkt_tab", quiet=True)
                    from nltk.tokenize import sent_tokenize
                    from sklearn.feature_extraction.text import TfidfVectorizer
                    text_to_sum = " ".join(insurer_reviews[:20])
                    sentences = sent_tokenize(text_to_sum)[:100]
                    tv = TfidfVectorizer(stop_words="english")
                    mat = tv.fit_transform(sentences)
                    scores = mat.sum(axis=1).A1
                    top_idx = heapq.nlargest(5, range(len(scores)), key=lambda i: scores[i])
                    summary = " ".join([sentences[i] for i in sorted(top_idx)])
            except Exception as e:
                summary = f"Error: {e}"

        st.info(f"**Summary for {sel_ins}:**")
        st.write(summary)

        # Quick stats
        ins_df = df[df["assureur"] == sel_ins]
        c1, c2 = st.columns(2)
        c1.metric("Total Reviews", len(ins_df))
        c2.metric("Avg Rating", f"{ins_df['note'].mean():.2f} ★")

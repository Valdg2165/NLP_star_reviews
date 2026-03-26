# NLP Project 2 — Quick Start

## Project Structure

```
Projet 2/
├── Traduction avis clients/   # Raw xlsx data (35 files, 34 435 reviews)
├── data/                      # Processed parquet/csv outputs
├── models/                    # Saved models + FAISS index + TensorBoard logs
├── notebooks/                 # Analysis scripts (run as Jupyter or VS Code cells)
│   ├── 01_exploration_cleaning.py   # EDA, word clouds, data cleaning, spell check
│   ├── 02_topic_modeling.py         # LDA, NMF, zero-shot categories
│   ├── 03_embeddings.py             # Word2Vec, GloVe, SBERT, FAISS index
│   └── 04_supervised_learning.py    # TF-IDF+ML, CNN, LSTM, DistilBERT, LIME
├── src/
│   ├── data_loader.py         # Load/merge xlsx, sentiment labels, stats
│   └── preprocessing.py       # Text cleaning, tokenization, lemmatization
├── app/
│   ├── app.py                 # Streamlit home page
│   └── pages/
│       ├── 1_Prediction.py    # Star + category prediction + LIME explanation
│       ├── 2_Insurer_Analysis.py  # Metrics, heatmaps, AI summaries
│       ├── 3_Search.py        # Keyword + semantic search
│       └── 4_RAG_QA.py        # Retrieval-Augmented QA
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Run Order

Run the notebooks **in order** (each produces outputs needed by the next):

```bash
# Option A: VS Code (open as Jupyter notebooks with # %% cells)
# Option B: Convert to .ipynb first
pip install jupytext
jupytext --to notebook notebooks/01_exploration_cleaning.py
jupyter notebook notebooks/01_exploration_cleaning.ipynb

# Repeat for 02, 03, 04
```

## Launch the Streamlit App

```bash
streamlit run app/app.py
```

## Optional: GloVe Embeddings

1. Download `glove.6B.zip` from https://nlp.stanford.edu/projects/glove/
2. Extract `glove.6B.100d.txt` to `models/glove/`
3. Re-run notebook 03 and 04

## TensorBoard

```bash
tensorboard --logdir models/tensorboard
```
Then open http://localhost:6006 in your browser.

## Scoring Checklist

| Criterion | Notebook/File | Status |
|-----------|--------------|--------|
| Data cleaning + frequent words | 01 | ✅ |
| Spelling correction | 01 | ✅ |
| Summary/translation/generation | 02 (zero-shot) | ✅ |
| Topic modeling (LDA + NMF) | 02 | ✅ |
| Word2Vec training | 03 | ✅ |
| GloVe loading | 03 | ✅ |
| t-SNE + TensorBoard visualization | 03 | ✅ |
| Cosine / Euclidean distance | 03 | ✅ |
| Semantic search (bonus) | 03 | ✅ |
| TF-IDF + classical ML | 04 | ✅ |
| Embedding layer (Keras) | 04 | ✅ |
| Pretrained GloVe + BiLSTM | 04 | ✅ |
| CNN model | 04 | ✅ |
| DistilBERT fine-tuning | 04 | ✅ |
| SBERT + LR (USE equivalent) | 04 | ✅ |
| Model comparison table | 04 | ✅ |
| Error analysis | 04 | ✅ |
| LIME explanation | 04 + App page 1 | ✅ |
| Streamlit Prediction app | pages/1 | ✅ |
| Streamlit Summary app | pages/2 tab 4 | ✅ |
| Streamlit Explanation (LIME) | pages/1 | ✅ |
| Streamlit IR / Search | pages/3 | ✅ |
| Streamlit RAG | pages/4 | ✅ |
| Streamlit QA | pages/4 | ✅ |

# NLP Project 2 — Insurance Customer Review Analysis

End-to-end NLP pipeline on **34,435 French insurance customer reviews**: data cleaning, topic modeling, word embeddings, supervised learning, and a Streamlit web app.

## Overview

| Stat | Value |
|------|-------|
| Reviews | 34,435 |
| Insurers | 56 |
| Products | 13 |
| Average Rating | 3.27 / 5 |

## Project Structure

```
.
├── Traduction avis clients/   # Raw source data (35 xlsx files)
├── data/                      # Processed datasets and visualizations
├── models/                    # Trained models (pkl, keras, safetensors)
├── notebooks/                 # Analysis notebooks (run in order)
│   ├── 01_exploration_cleaning.py
│   ├── 02_topic_modeling.py
│   ├── 03_embeddings.py
│   └── 04_supervised_learning.py
├── app/                       # Streamlit web application
│   ├── app.py                 # Home page
│   └── pages/
│       ├── 1_Prediction.py
│       ├── 2_Insurer_Analysis.py
│       ├── 3_Search.py
│       └── 4_RAG_QA.py
├── src/                       # Utility modules
│   ├── data_loader.py
│   └── preprocessing.py
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
python -m spacy download fr_core_news_sm
```

**Optional** — GloVe pre-trained embeddings (for notebook 03):
Download `glove.6B.zip` from [Stanford NLP](https://nlp.stanford.edu/projects/glove/) and extract into `models/`.

## Usage

### Run the pipeline

Execute notebooks in order — each builds on the previous outputs:

```bash
# 1. Load, clean, and explore data
jupyter nbconvert --to notebook --execute notebooks/01_exploration_cleaning.ipynb

# 2. Topic modeling (LDA, NMF, zero-shot)
jupyter nbconvert --to notebook --execute notebooks/02_topic_modeling.ipynb

# 3. Word embeddings (Word2Vec, SBERT, FAISS)
jupyter nbconvert --to notebook --execute notebooks/03_embeddings.ipynb

# 4. Supervised learning (LR, SVM, CNN, DistilBERT)
jupyter nbconvert --to notebook --execute notebooks/04_supervised_learning.ipynb
```

### Launch the app

```bash
streamlit run app/app.py
```

## Notebooks

### 01 — Data Exploration & Cleaning
- Loads 35 xlsx files and merges them into a single dataset
- EDA: rating distribution, top insurers, word clouds, bigrams
- Text preprocessing: normalization, spell-checking, tokenization, lemmatization
- Outputs: `data/reviews_full.parquet`

### 02 — Topic Modeling
- **LDA** (8 topics) with CountVectorizer
- **NMF** with TF-IDF
- **Zero-shot classification** with `facebook/bart-large-mnli` to assign categories (Pricing, Coverage, Claims, etc.)
- Outputs: category assignments, topic visualizations

### 03 — Word Embeddings
- **Word2Vec** (Skip-gram, 100d) trained on the reviews corpus
- **GloVe** pre-trained embeddings (optional)
- **SBERT** sentence embeddings for semantic similarity
- **FAISS** index for fast nearest-neighbor search
- **t-SNE** + **TensorBoard** for embedding visualization
- Outputs: `models/word2vec_insurance.model`, `models/faiss_sbert.index`

### 04 — Supervised Learning
Trains and compares models for star rating prediction (1–5):

| Model | Type |
|-------|------|
| TF-IDF + Logistic Regression | Classical ML |
| TF-IDF + SVM | Classical ML |
| CNN | Deep Learning |
| GloVe + LSTM/GRU | Deep Learning |
| SBERT + Logistic Regression | Embeddings |
| DistilBERT (fine-tuned) | Transformer |

Includes confusion matrices, model comparison table, and **LIME** explanations.

## Streamlit App

### Home
Dataset overview: key metrics, rating distribution, top insurers.

### Page 1 — Prediction
Enter any review text and get:
- Star rating prediction from multiple models
- Product category classification
- LIME feature importance explanation

### Page 2 — Insurer Analysis
- Filter by insurer, product, or minimum review count
- Heatmaps and aggregate metrics
- AI-generated insurer summaries

### Page 3 — Search
- **Keyword search**: full-text filtering with insurer/product/rating filters
- **Semantic search**: FAISS + SBERT for meaning-based retrieval

### Page 4 — RAG / QA
Ask questions about the review corpus (e.g., *"What are the most common complaints?"*).
Retrieves relevant reviews via FAISS and generates grounded answers using an LLM (LangChain).

## Tech Stack

- **NLP**: spaCy, NLTK, HuggingFace Transformers, Sentence-Transformers, Gensim
- **ML**: scikit-learn, TensorFlow/Keras, PyTorch
- **Search**: FAISS
- **RAG**: LangChain + OpenAI
- **Explainability**: LIME, SHAP
- **App**: Streamlit
- **Data**: pandas, numpy, plotly, seaborn

# %% [markdown]
# # Notebook 2 — Topic Modeling
# LDA · NMF · Category detection (zero-shot)

# %%
import sys, os
sys.path.insert(0, os.path.join(os.getcwd(), ".."))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import NMF, LatentDirichletAllocation

sns.set_theme(style="whitegrid")

# %%
df = pd.read_parquet("../data/reviews_full.parquet")
print(df.shape)

# Use cleaned text
corpus = df["text_clean"].fillna("").tolist()
print("Sample:", corpus[0])

# %% [markdown]
# ## 1. Vectorization

# %%
# Count vectorizer for LDA
cv = CountVectorizer(max_df=0.90, min_df=5, max_features=5000, ngram_range=(1, 2))
X_count = cv.fit_transform(corpus)

# TF-IDF for NMF
tfidf = TfidfVectorizer(max_df=0.90, min_df=5, max_features=5000, ngram_range=(1, 2))
X_tfidf = tfidf.fit_transform(corpus)

print(f"Vocabulary size: {len(cv.get_feature_names_out())}")

# %% [markdown]
# ## 2. LDA — Latent Dirichlet Allocation

# %%
N_TOPICS = 8

lda = LatentDirichletAllocation(
    n_components=N_TOPICS,
    max_iter=15,
    learning_method="online",
    learning_offset=50.0,
    random_state=42,
    n_jobs=-1,
)
lda.fit(X_count)
print("LDA perplexity:", lda.perplexity(X_count))

# %%
def print_topics(model, feature_names, n_top=12, title="Topics"):
    print(f"\n{'='*60}")
    print(f"{title}")
    print('='*60)
    for i, topic in enumerate(model.components_):
        top_words = [feature_names[j] for j in topic.argsort()[:-n_top-1:-1]]
        print(f"Topic {i+1:2d}: {', '.join(top_words)}")

cv_features = cv.get_feature_names_out()
print_topics(lda, cv_features, title="LDA Topics")

# %%
# Assign dominant topic to each document
lda_doc_topics = lda.transform(X_count)
df["lda_topic"] = lda_doc_topics.argmax(axis=1)
df["lda_topic_prob"] = lda_doc_topics.max(axis=1)

topic_names_lda = {
    0: "Customer Service",
    1: "Pricing",
    2: "Claims Processing",
    3: "Coverage",
    4: "Digital/Online",
    5: "Enrollment",
    6: "Cancellation",
    7: "General Feedback",
}
df["lda_topic_label"] = df["lda_topic"].map(topic_names_lda)

# %%
# Visualize topic distribution
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

topic_dist = df["lda_topic_label"].value_counts()
topic_dist.plot(kind="barh", ax=axes[0], color=sns.color_palette("tab10", len(topic_dist)))
axes[0].set_title("LDA: Document Count per Topic")

# Topic distribution vs rating
pivot = df.groupby(["lda_topic_label", "note"]).size().unstack(fill_value=0)
pivot.plot(kind="bar", ax=axes[1], colormap="Blues")
axes[1].set_title("LDA: Topics vs Star Ratings")
axes[1].set_xlabel("")
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=30, ha="right")
axes[1].legend(title="Stars")
plt.tight_layout()
plt.savefig("../data/02_lda_topics.png", dpi=150)
plt.show()

# %% [markdown]
# ## 3. NMF — Non-negative Matrix Factorization

# %%
nmf = NMF(n_components=N_TOPICS, random_state=42, max_iter=400)
nmf.fit(X_tfidf)

tfidf_features = tfidf.get_feature_names_out()
print_topics(nmf, tfidf_features, title="NMF Topics")

# %%
nmf_doc_topics = nmf.transform(X_tfidf)
df["nmf_topic"] = nmf_doc_topics.argmax(axis=1)

topic_names_nmf = {
    0: "Pricing",
    1: "Customer Service",
    2: "Claims Processing",
    3: "Coverage",
    4: "Enrollment",
    5: "Digital/Online",
    6: "Cancellation",
    7: "General Feedback",
}
df["nmf_topic_label"] = df["nmf_topic"].map(topic_names_nmf)

# %% [markdown]
# ## 4. Zero-Shot Category Classification (HuggingFace)

# %%
# We use a small sample for zero-shot (it's slow without GPU)
from transformers import pipeline

CATEGORIES = [
    "Pricing", "Coverage", "Customer Service",
    "Claims Processing", "Enrollment", "Cancellation", "General Feedback"
]

sample_df = df.sample(500, random_state=42).copy()

print("Loading zero-shot classifier...")
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

def classify_zero_shot(text: str) -> str:
    try:
        result = classifier(str(text)[:512], CATEGORIES, multi_label=False)
        return result["labels"][0]
    except Exception:
        return "Unknown"

print("Running zero-shot on 500 reviews (may take several minutes)...")
sample_df["zero_shot_category"] = sample_df["avis_en"].fillna("").apply(classify_zero_shot)
print("Done.")
sample_df["zero_shot_category"].value_counts()

# %%
# Visualize zero-shot results
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sample_df["zero_shot_category"].value_counts().plot(kind="bar", ax=axes[0], color=sns.color_palette("Set2", 7))
axes[0].set_title("Zero-Shot: Category Distribution (sample)")
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=30, ha="right")

# Category vs rating
pivot_zs = sample_df.groupby(["zero_shot_category", "note"]).size().unstack(fill_value=0)
pivot_zs.plot(kind="bar", ax=axes[1], colormap="viridis")
axes[1].set_title("Zero-Shot: Category vs Star Rating")
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=30, ha="right")
axes[1].legend(title="Stars")
plt.tight_layout()
plt.savefig("../data/02_zeroshot_categories.png", dpi=150)
plt.show()

# %% [markdown]
# ## 5. Keyword-Based Category (fast, heuristic)

# %%
from src.data_loader import get_category_mapping

CATEGORY_KEYWORDS = get_category_mapping()

def keyword_category(text: str) -> str:
    text = str(text).lower()
    scores = {cat: sum(kw in text for kw in kws) for cat, kws in CATEGORY_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "General Feedback"

df["category"] = df["avis_en"].fillna("").apply(keyword_category)
print(df["category"].value_counts())

# %% [markdown]
# ## 6. Save

# %%
df.to_parquet("../data/reviews_full.parquet", index=False)
print(f"Saved with topic columns: {[c for c in df.columns if 'topic' in c or 'category' in c]}")

# Merge zero-shot sample back
sample_df[["zero_shot_category"]].to_parquet("../data/zero_shot_sample.parquet")
print("Zero-shot sample saved.")

# %% [markdown]
# # Notebook 1 — Data Exploration & Cleaning
# Insurance reviews dataset · NLP Project 2

# %% [markdown]
# ## 1. Setup & Data Loading

# %%
import sys, os
sys.path.insert(0, os.path.join(os.getcwd(), ".."))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from wordcloud import WordCloud
import nltk, re

from src.data_loader import load_raw_data, add_sentiment_column, summary_stats
from src.preprocessing import basic_clean, full_preprocess, preprocess_dataframe, spell_correct_batch

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)

# %%
df = load_raw_data()
print(df.shape)
df.head(3)

# %% [markdown]
# ## 2. Initial Data Overview

# %%
print(df.dtypes)
print("\nMissing values:\n", df.isna().sum())

# %%
stats = summary_stats(df)
for k, v in stats.items():
    print(f"{k}: {v}")

# %% [markdown]
# ## 3. Target Variable — Star Ratings

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Distribution
note_counts = df["note"].value_counts().sort_index()
axes[0].bar(note_counts.index.astype(int), note_counts.values, color=sns.color_palette("Blues_d", 5))
axes[0].set_xlabel("Star Rating")
axes[0].set_ylabel("Count")
axes[0].set_title("Distribution of Star Ratings")
for i, v in zip(note_counts.index.astype(int), note_counts.values):
    axes[0].text(i, v + 50, str(v), ha="center", fontsize=9)

# Sentiment
df = add_sentiment_column(df)
sent_counts = df["sentiment"].value_counts()
axes[1].pie(sent_counts.values, labels=sent_counts.index,
            autopct="%1.1f%%", colors=["#e74c3c", "#f39c12", "#2ecc71"])
axes[1].set_title("Sentiment Distribution (3-class)")

plt.tight_layout()
plt.savefig("../data/01_rating_distribution.png", dpi=150)
plt.show()

# %% [markdown]
# ## 4. Insurer & Product Analysis

# %%
top_insurers = df.groupby("assureur")["note"].agg(["count", "mean"]).sort_values("count", ascending=False).head(15)
top_insurers.columns = ["review_count", "avg_rating"]

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
top_insurers["review_count"].plot(kind="barh", ax=axes[0], color="#3498db")
axes[0].set_title("Top 15 Insurers by Review Count")
axes[0].set_xlabel("Number of Reviews")

top_insurers["avg_rating"].sort_values().plot(kind="barh", ax=axes[1], color="#e67e22")
axes[1].set_title("Average Rating by Insurer")
axes[1].set_xlabel("Average Star Rating")
axes[1].axvline(df["note"].mean(), color="red", linestyle="--", label=f"Global avg: {df['note'].mean():.2f}")
axes[1].legend()

plt.tight_layout()
plt.savefig("../data/01_insurer_analysis.png", dpi=150)
plt.show()

# %%
# Product breakdown
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
prod_counts = df["produit"].value_counts().head(8)
prod_counts.plot(kind="bar", ax=axes[0], color=sns.color_palette("Set2", len(prod_counts)))
axes[0].set_title("Reviews per Product")
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=30)

prod_avg = df.groupby("produit")["note"].mean().sort_values().head(8)
prod_avg.plot(kind="barh", ax=axes[1], color=sns.color_palette("Set3", len(prod_avg)))
axes[1].set_title("Average Rating per Product")
plt.tight_layout()
plt.savefig("../data/01_product_analysis.png", dpi=150)
plt.show()

# %% [markdown]
# ## 5. Text Length Analysis

# %%
df["text_length_en"] = df["avis_en"].fillna("").str.split().str.len()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(df["text_length_en"].clip(0, 200), bins=50, color="#9b59b6", edgecolor="white")
axes[0].set_title("Review Length Distribution (words)")
axes[0].set_xlabel("Word Count")

sns.boxplot(x="note", y="text_length_en", data=df[df["text_length_en"] < 200], ax=axes[1], palette="Blues")
axes[1].set_title("Review Length vs Star Rating")
axes[1].set_xlabel("Star Rating")
axes[1].set_ylabel("Word Count")
plt.tight_layout()
plt.show()

print(f"Median review length: {df['text_length_en'].median():.0f} words")
print(f"Reviews with <5 words: {(df['text_length_en'] < 5).sum()}")

# %% [markdown]
# ## 6. Frequent Words & N-grams

# %%
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)

STOP = set(stopwords.words("english")) | {"insurance", "insurer", "company"}

def tokenize_for_freq(text):
    tokens = word_tokenize(str(text).lower())
    return [t for t in tokens if t.isalpha() and t not in STOP and len(t) > 2]

# Flatten all tokens
all_tokens = []
for text in df["avis_en"].dropna():
    all_tokens.extend(tokenize_for_freq(text))

freq = Counter(all_tokens)
top50 = freq.most_common(50)

# %%
# Word Cloud
wc = WordCloud(width=900, height=400, background_color="white",
               colormap="Blues", max_words=100)
wc.generate_from_frequencies(dict(top50))

plt.figure(figsize=(14, 5))
plt.imshow(wc, interpolation="bilinear")
plt.axis("off")
plt.title("Most Frequent Words in Reviews (English)")
plt.tight_layout()
plt.savefig("../data/01_wordcloud.png", dpi=150)
plt.show()

# %%
# Top 20 unigrams bar chart
words, counts = zip(*top50[:20])
plt.figure(figsize=(10, 5))
plt.barh(list(words)[::-1], list(counts)[::-1], color=sns.color_palette("viridis", 20))
plt.title("Top 20 Most Frequent Words")
plt.xlabel("Frequency")
plt.tight_layout()
plt.savefig("../data/01_top_words.png", dpi=150)
plt.show()

# %%
# Bigrams
from nltk.util import ngrams as nltk_ngrams

all_bigrams = []
for text in df["avis_en"].dropna():
    tokens = tokenize_for_freq(text)
    all_bigrams.extend([" ".join(bg) for bg in nltk_ngrams(tokens, 2)])

top_bigrams = Counter(all_bigrams).most_common(20)
bg_words, bg_counts = zip(*top_bigrams)
plt.figure(figsize=(10, 5))
plt.barh(list(bg_words)[::-1], list(bg_counts)[::-1], color=sns.color_palette("plasma", 20))
plt.title("Top 20 Most Frequent Bigrams")
plt.xlabel("Frequency")
plt.tight_layout()
plt.savefig("../data/01_top_bigrams.png", dpi=150)
plt.show()

# %% [markdown]
# ## 7. Data Cleaning Pipeline

# %%
# Drop rows with no review text
print(f"Rows before cleaning: {len(df)}")
df_clean = df.dropna(subset=["avis_en"]).copy()
df_clean = df_clean[df_clean["avis_en"].str.strip() != ""]

# Drop duplicates on review text
df_clean = df_clean.drop_duplicates(subset=["avis_en"])
print(f"Rows after dedup: {len(df_clean)}")

# Filter extreme lengths
df_clean = df_clean[(df_clean["text_length_en"] >= 3) & (df_clean["text_length_en"] <= 500)]
print(f"Rows after length filter: {len(df_clean)}")

# Parse dates
df_clean["date_publication"] = pd.to_datetime(df_clean["date_publication"], format="%d/%m/%Y", errors="coerce")
df_clean["year"] = df_clean["date_publication"].dt.year

# %%
# Apply full preprocessing
print("Preprocessing text... (may take a few minutes)")
df_clean = preprocess_dataframe(df_clean, text_col="avis_en", lang="english")
print("Done.")
df_clean[["avis_en", "text_clean"]].head(3)

# %% [markdown]
# ## 8. Spelling Correction (sample)
#
# Full spelling correction on 34k reviews is expensive. We demonstrate it on a 500-review sample.

# %%
sample_idx = df_clean.sample(500, random_state=42).index
sample_texts = df_clean.loc[sample_idx, "avis_en"].tolist()
corrected = spell_correct_batch(sample_texts)

# Show a few corrections
for orig, corr in zip(sample_texts[:5], corrected[:5]):
    if orig != corr:
        print(f"ORIG: {orig[:100]}")
        print(f"CORR: {corr[:100]}")
        print()

# %%
# For the full dataset, store cleaned text in avis_cor_en
df_clean.loc[sample_idx, "avis_cor_en"] = corrected
print("Spelling correction applied to sample.")

# %% [markdown]
# ## 9. Save Cleaned Dataset

# %%
os.makedirs("../data", exist_ok=True)
df_clean.to_parquet("../data/reviews_full.parquet", index=False)
df_clean.to_csv("../data/reviews_full.csv", index=False)

print(f"Saved {len(df_clean):,} cleaned reviews.")
print(df_clean.columns.tolist())
df_clean.head(3)

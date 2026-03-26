# %% [markdown]
# # Notebook 3 — Word Embeddings
# Word2Vec · GloVe · Visualization (Matplotlib + TensorBoard) · Semantic Search

# %%
import sys, os
sys.path.insert(0, os.path.join(os.getcwd(), ".."))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
import gensim
from gensim.models import Word2Vec
import nltk
from nltk.tokenize import word_tokenize

nltk.download("punkt", quiet=True)

# %%
df = pd.read_parquet("../data/reviews_full.parquet")

# Tokenize text for Word2Vec training
sentences = [word_tokenize(str(t).lower()) for t in df["text_clean"].fillna("")]
sentences = [s for s in sentences if len(s) > 2]
print(f"Training on {len(sentences):,} sentences")

# %% [markdown]
# ## 1. Word2Vec Training

# %%
w2v_model = Word2Vec(
    sentences=sentences,
    vector_size=100,
    window=5,
    min_count=5,
    workers=4,
    epochs=10,
    sg=1,  # Skip-gram
)

w2v_model.save("../models/word2vec_insurance.model")
print(f"Vocabulary size: {len(w2v_model.wv)}")

# %%
# Inspect similar words
print("Words similar to 'service':")
for word, score in w2v_model.wv.most_similar("service", topn=10):
    print(f"  {word:<20} {score:.4f}")

print("\nWords similar to 'price':")
for word, score in w2v_model.wv.most_similar("price", topn=10):
    print(f"  {word:<20} {score:.4f}")

print("\nWords similar to 'claim':")
for word, score in w2v_model.wv.most_similar("claim", topn=10):
    print(f"  {word:<20} {score:.4f}")

# %%
# Cosine and Euclidean distances
def cosine_dist(w1, w2, model):
    v1 = model.wv[w1]
    v2 = model.wv[w2]
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return 1 - cos

def euclidean_dist(w1, w2, model):
    return np.linalg.norm(model.wv[w1] - model.wv[w2])

pairs = [("service", "support"), ("price", "expensive"), ("claim", "refund"), ("service", "price")]
print("\nWord pair distances:")
print(f"{'Pair':<30} {'Cosine Dist':>15} {'Euclidean Dist':>15}")
for w1, w2 in pairs:
    if w1 in w2v_model.wv and w2 in w2v_model.wv:
        print(f"({w1}, {w2})".ljust(30) +
              f"{cosine_dist(w1, w2, w2v_model):>15.4f}" +
              f"{euclidean_dist(w1, w2, w2v_model):>15.4f}")

# %% [markdown]
# ## 2. Word2Vec Visualization (t-SNE)

# %%
FOCUS_WORDS = [
    "service", "price", "claim", "cover", "cancel", "refund",
    "fast", "slow", "good", "bad", "cheap", "expensive",
    "friendly", "rude", "helpful", "useless", "excellent", "terrible",
    "policy", "contract", "agent", "phone", "online", "website",
]

# Extend with similar words
extended = set(FOCUS_WORDS)
for w in FOCUS_WORDS:
    if w in w2v_model.wv:
        for sim_w, _ in w2v_model.wv.most_similar(w, topn=3):
            extended.add(sim_w)
extended = [w for w in extended if w in w2v_model.wv]

vectors = np.array([w2v_model.wv[w] for w in extended])
labels = extended

# t-SNE reduction
tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(extended)//2))
coords = tsne.fit_transform(vectors)

# %%
fig, ax = plt.subplots(figsize=(14, 10))
ax.scatter(coords[:, 0], coords[:, 1], s=30, alpha=0.7)
for i, word in enumerate(labels):
    color = "red" if word in FOCUS_WORDS else "gray"
    ax.annotate(word, (coords[i, 0], coords[i, 1]),
                fontsize=8, color=color, alpha=0.9)
ax.set_title("Word2Vec Embeddings — t-SNE Visualization")
ax.set_xlabel("t-SNE dim 1")
ax.set_ylabel("t-SNE dim 2")
plt.tight_layout()
plt.savefig("../data/03_w2v_tsne.png", dpi=150)
plt.show()

# %% [markdown]
# ## 3. TensorBoard Embedding Projection

# %%
import os, io
os.makedirs("../models/tensorboard", exist_ok=True)

# Save vectors and metadata for TensorBoard
tb_words = [w for w in w2v_model.wv.index_to_key[:500] if w.isalpha()]
tb_vecs = np.array([w2v_model.wv[w] for w in tb_words])

np.savetxt("../models/tensorboard/vectors.tsv", tb_vecs, delimiter="\t")
with open("../models/tensorboard/metadata.tsv", "w", encoding="utf-8") as f:
    f.write("word\n")
    for w in tb_words:
        f.write(w + "\n")

print("TensorBoard files saved to ../models/tensorboard/")
print("To visualize: projector.tensorflow.org → Upload files")

# %% [markdown]
# ## 4. GloVe Embeddings
#
# Download GloVe (glove.6B.100d.txt) from https://nlp.stanford.edu/projects/glove/
# and place in models/glove/

# %%
GLOVE_PATH = "../models/glove/glove.6B.100d.txt"

def load_glove(path: str) -> dict:
    """Load GloVe word vectors from file."""
    embeddings = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            values = line.split()
            word = values[0]
            vec = np.array(values[1:], dtype="float32")
            embeddings[word] = vec
    print(f"Loaded {len(embeddings):,} GloVe vectors.")
    return embeddings

if os.path.exists(GLOVE_PATH):
    glove = load_glove(GLOVE_PATH)

    # Compare GloVe and Word2Vec similarity for common words
    insurance_words = ["insurance", "service", "price", "claim", "cover", "cancel"]
    print("\nGloVe most similar to 'insurance':")
    query = glove.get("insurance")
    if query is not None:
        glove_matrix = np.array(list(glove.values()))
        glove_words = list(glove.keys())
        sims = cosine_similarity([query], glove_matrix)[0]
        top_idx = sims.argsort()[-11:][::-1]
        for i in top_idx:
            if glove_words[i] != "insurance":
                print(f"  {glove_words[i]:<20} {sims[i]:.4f}")
else:
    print(f"GloVe not found at {GLOVE_PATH}.")
    print("Download from https://nlp.stanford.edu/projects/glove/ and place in models/glove/")

# %% [markdown]
# ## 5. Document Embeddings (Sentence-BERT)

# %%
from sentence_transformers import SentenceTransformer

print("Loading Sentence-BERT model...")
sbert = SentenceTransformer("all-MiniLM-L6-v2")

# Encode a sample for demonstration / semantic search
sample = df.sample(2000, random_state=42).copy()
sample_texts = sample["avis_en"].fillna("").tolist()

print("Encoding 2000 reviews...")
embeddings = sbert.encode(sample_texts, batch_size=64, show_progress_bar=True)
print(f"Embedding matrix shape: {embeddings.shape}")

# Save embeddings
np.save("../models/sbert_sample_embeddings.npy", embeddings)
sample[["avis_en", "note", "assureur"]].to_parquet("../models/sbert_sample_meta.parquet", index=False)
print("Saved.")

# %% [markdown]
# ## 6. Semantic Search with FAISS

# %%
import faiss

dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)  # Inner product = cosine sim after normalization

# Normalize for cosine similarity
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
normed = embeddings / norms
index.add(normed.astype("float32"))

def semantic_search(query: str, top_k: int = 5):
    qvec = sbert.encode([query])
    qvec = qvec / np.linalg.norm(qvec)
    scores, indices = index.search(qvec.astype("float32"), top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        results.append({
            "score": float(score),
            "review": sample_texts[idx][:200],
            "stars": sample.iloc[idx]["note"],
            "insurer": sample.iloc[idx]["assureur"],
        })
    return results

# Demo
print("\nSemantic search: 'bad customer service experience'\n")
for r in semantic_search("bad customer service experience"):
    print(f"[{r['stars']}★ | {r['insurer']}] score={r['score']:.3f}")
    print(f"  {r['review']}")
    print()

# Save FAISS index
faiss.write_index(index, "../models/faiss_sbert.index")
print("FAISS index saved.")

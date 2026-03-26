# %% [markdown]
# # Notebook 4 — Supervised Learning
# Task: Predict star rating (1-5) from review text
# Models: TF-IDF+ML · Embedding layer · Pretrained GloVe · BERT · Comparison

# %%
import sys, os
sys.path.insert(0, os.path.join(os.getcwd(), ".."))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# Sklearn
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline
import joblib

# Deep Learning
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, TensorBoard

sns.set_theme(style="whitegrid")
np.random.seed(42)
tf.random.set_seed(42)

# %% [markdown]
# ## 0. Data Preparation

# %%
df = pd.read_parquet("../data/reviews_full.parquet")

# Use English text, drop nulls
df = df.dropna(subset=["avis_en", "note"]).copy()
df["note"] = df["note"].astype(int)

# Label column (0-indexed for keras)
df["label"] = df["note"] - 1   # 0..4

X_raw = df["avis_en"].tolist()
X_clean = df["text_clean"].fillna("").tolist()
y = df["label"].values

# 3-class sentiment (easier baseline)
from src.data_loader import add_sentiment_column, get_sentiment_label
df = add_sentiment_column(df)
SENT_MAP = {"negative": 0, "neutral": 1, "positive": 2}
y_sent = df["sentiment"].map(SENT_MAP).values

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, stratify=y
)
X_train_cl, X_test_cl, y_train_s, y_test_s = train_test_split(
    X_clean, y_sent, test_size=0.2, random_state=42, stratify=y_sent
)

print(f"Train: {len(X_train_raw):,}  Test: {len(X_test_raw):,}")
print(f"Class distribution: {Counter(y_train)}")

# %% [markdown]
# ## 1. TF-IDF + Classical ML Models

# %%
def evaluate(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="weighted")
    print(f"\n{'='*50}")
    print(f"Model: {name}")
    print(f"Accuracy: {acc:.4f}  |  Weighted F1: {f1:.4f}")
    print(classification_report(y_true, y_pred))
    return {"model": name, "accuracy": acc, "f1_weighted": f1}

results = []

# Domain stopwords — très fréquents dans toutes les reviews, non discriminants
DOMAIN_STOPWORDS = [
    "insurance", "insurer", "company", "customer", "service",
    "policy", "get", "also", "would", "could", "one", "us",
]

# %%
# 1a. Logistic Regression
lr_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=20000, ngram_range=(1, 2), sublinear_tf=True,
        stop_words="english",          # filtre is/was/the/a/...
        min_df=3,                      # ignore les mots très rares
    )),
    ("clf", LogisticRegression(max_iter=1000, C=5.0, class_weight="balanced")),
])
lr_pipe.fit(X_train_raw, y_train)
y_pred_lr = lr_pipe.predict(X_test_raw)
results.append(evaluate("TF-IDF + Logistic Regression (5-class)", y_test, y_pred_lr))
joblib.dump(lr_pipe, "../models/lr_tfidf.pkl")

# %%
# 1b. Linear SVM
svm_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=20000, ngram_range=(1, 2), sublinear_tf=True,
        stop_words="english",
        min_df=3,
    )),
    ("clf", LinearSVC(max_iter=2000, C=1.0, class_weight="balanced")),
])
svm_pipe.fit(X_train_raw, y_train)
y_pred_svm = svm_pipe.predict(X_test_raw)
results.append(evaluate("TF-IDF + LinearSVC (5-class)", y_test, y_pred_svm))
joblib.dump(svm_pipe, "../models/svm_tfidf.pkl")

# %%
# 1c. Sentiment (3-class) with Logistic Regression
sent_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)),
    ("clf", LogisticRegression(max_iter=1000, C=3.0, class_weight="balanced")),
])
sent_pipe.fit(X_train_cl, y_train_s)
y_pred_sent = sent_pipe.predict(X_test_cl)
results.append(evaluate("TF-IDF + LR Sentiment (3-class)", y_test_s, y_pred_sent))
joblib.dump(sent_pipe, "../models/sentiment_lr.pkl")

# %%
# Confusion matrix for best classical model
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
cm = confusion_matrix(y_test, y_pred_lr)
disp = ConfusionMatrixDisplay(cm, display_labels=["1★","2★","3★","4★","5★"])
disp.plot(ax=axes[0], colorbar=False)
axes[0].set_title("Logistic Regression — Confusion Matrix")

cm_svm = confusion_matrix(y_test, y_pred_svm)
disp2 = ConfusionMatrixDisplay(cm_svm, display_labels=["1★","2★","3★","4★","5★"])
disp2.plot(ax=axes[1], colorbar=False)
axes[1].set_title("LinearSVC — Confusion Matrix")
plt.tight_layout()
plt.savefig("../data/04_classical_confusion.png", dpi=150)
plt.show()

# %% [markdown]
# ## 2. Basic Embedding Layer Model (Keras)

# %%
MAX_WORDS = 15000
MAX_LEN = 100
EMBED_DIM = 64

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train_raw)

X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train_raw), maxlen=MAX_LEN)
X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test_raw), maxlen=MAX_LEN)

# Save tokenizer
import json
with open("../models/tokenizer.json", "w") as f:
    json.dump(tokenizer.to_json(), f)

# %%
def build_embedding_model(vocab_size, embed_dim, max_len, num_classes):
    inp = Input(shape=(max_len,))
    x = layers.Embedding(vocab_size, embed_dim, name="embedding")(inp)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    model = Model(inp, out)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

embed_model = build_embedding_model(MAX_WORDS, EMBED_DIM, MAX_LEN, 5)
embed_model.summary()

# %%
os.makedirs("../models/tensorboard/embed", exist_ok=True)

history_embed = embed_model.fit(
    X_train_seq, y_train,
    validation_split=0.1,
    epochs=15,
    batch_size=128,
    callbacks=[
        EarlyStopping(patience=3, restore_best_weights=True),
        TensorBoard(log_dir="../models/tensorboard/embed", embeddings_freq=1,
                    embeddings_metadata={"embedding": "../tensorboard/metadata.tsv"}),
    ],
    verbose=1,
)

embed_model.save("../models/embed_model.keras")

y_pred_embed = embed_model.predict(X_test_seq).argmax(axis=1)
results.append(evaluate("Basic Embedding Layer (Keras)", y_test, y_pred_embed))

# %%
# Plot training curves
def plot_history(history, title):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="val")
    axes[0].set_title(f"{title} — Loss")
    axes[0].legend()
    axes[1].plot(history.history["accuracy"], label="train")
    axes[1].plot(history.history["val_accuracy"], label="val")
    axes[1].set_title(f"{title} — Accuracy")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(f"../data/04_{title.replace(' ', '_')}.png", dpi=150)
    plt.show()

plot_history(history_embed, "Embedding Model")

# %% [markdown]
# ## 3. Pre-trained GloVe Embeddings

# %%
GLOVE_PATH = "../models/glove/glove.6B.100d.txt"
EMBED_DIM_GLOVE = 100

def load_glove_matrix(glove_path, tokenizer, max_words, embed_dim):
    """Build an embedding matrix from GloVe vectors."""
    glove = {}
    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            vals = line.split()
            glove[vals[0]] = np.array(vals[1:], dtype="float32")

    matrix = np.zeros((max_words, embed_dim))
    word_index = tokenizer.word_index
    hits, misses = 0, 0
    for word, i in word_index.items():
        if i >= max_words:
            continue
        vec = glove.get(word)
        if vec is not None:
            matrix[i] = vec
            hits += 1
        else:
            misses += 1
    print(f"GloVe hits: {hits}, misses: {misses}")
    return matrix

if os.path.exists(GLOVE_PATH):
    glove_matrix = load_glove_matrix(GLOVE_PATH, tokenizer, MAX_WORDS, EMBED_DIM_GLOVE)

    def build_glove_model(vocab_size, embed_matrix, max_len, num_classes):
        inp = Input(shape=(max_len,))
        x = layers.Embedding(vocab_size, EMBED_DIM_GLOVE,
                              weights=[embed_matrix],
                              trainable=False,
                              name="glove_embedding")(inp)
        x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
        x = layers.GlobalMaxPooling1D()(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(0.4)(x)
        out = layers.Dense(num_classes, activation="softmax")(x)
        model = Model(inp, out)
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return model

    glove_model = build_glove_model(MAX_WORDS, glove_matrix, MAX_LEN, 5)
    glove_model.summary()

    os.makedirs("../models/tensorboard/glove", exist_ok=True)
    history_glove = glove_model.fit(
        X_train_seq, y_train,
        validation_split=0.1,
        epochs=10,
        batch_size=128,
        callbacks=[
            EarlyStopping(patience=2, restore_best_weights=True),
            TensorBoard(log_dir="../models/tensorboard/glove", embeddings_freq=1),
        ],
        verbose=1,
    )

    glove_model.save("../models/glove_lstm_model.keras")
    y_pred_glove = glove_model.predict(X_test_seq).argmax(axis=1)
    results.append(evaluate("GloVe + BiLSTM", y_test, y_pred_glove))
    plot_history(history_glove, "GloVe BiLSTM")
else:
    print(f"GloVe not found at {GLOVE_PATH}. Skipping.")

# %% [markdown]
# ## 4. CNN Text Classification

# %%
def build_cnn_model(vocab_size, embed_dim, max_len, num_classes):
    inp = Input(shape=(max_len,))
    x = layers.Embedding(vocab_size, embed_dim)(inp)
    # Multiple kernel sizes
    branches = []
    for kernel in [2, 3, 4, 5]:
        b = layers.Conv1D(64, kernel, activation="relu")(x)
        b = layers.GlobalMaxPooling1D()(b)
        branches.append(b)
    x = layers.Concatenate()(branches)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    model = Model(inp, out)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

cnn_model = build_cnn_model(MAX_WORDS, EMBED_DIM, MAX_LEN, 5)
cnn_model.summary()

history_cnn = cnn_model.fit(
    X_train_seq, y_train,
    validation_split=0.1,
    epochs=10,
    batch_size=128,
    callbacks=[EarlyStopping(patience=3, restore_best_weights=True)],
    verbose=1,
)
cnn_model.save("../models/cnn_model.keras")
y_pred_cnn = cnn_model.predict(X_test_seq).argmax(axis=1)
results.append(evaluate("CNN Text Classifier", y_test, y_pred_cnn))
plot_history(history_cnn, "CNN Model")

# %% [markdown]
# ## 5. BERT Fine-tuning (DistilBERT)

# %%
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding
)
from datasets import Dataset
import torch

# Use a 3000-sample subset for fine-tuning demo (full dataset = ~45 min on GPU)
BERT_SAMPLE = 3000
idx = np.random.choice(len(X_train_raw), BERT_SAMPLE, replace=False)
X_bert_train = [X_train_raw[i] for i in idx]
y_bert_train = [y_train[i] for i in idx]
X_bert_test = X_test_raw[:600]
y_bert_test = y_test[:600]

bert_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize_fn(examples):
    return bert_tokenizer(examples["text"], truncation=True, max_length=128)

train_ds = Dataset.from_dict({"text": X_bert_train, "label": y_bert_train})
test_ds = Dataset.from_dict({"text": X_bert_test, "label": y_bert_test})
train_ds = train_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
test_ds = test_ds.map(tokenize_fn, batched=True, remove_columns=["text"])

bert_model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=5
)

training_args = TrainingArguments(
    output_dir="../models/distilbert",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    warmup_steps=50,
    weight_decay=0.01,
    logging_dir="../models/tensorboard/bert",
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_weighted": f1_score(labels, preds, average="weighted"),
    }

trainer = Trainer(
    model=bert_model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    tokenizer=bert_tokenizer,
    data_collator=DataCollatorWithPadding(bert_tokenizer),
    compute_metrics=compute_metrics,
)

trainer.train()
y_pred_bert = trainer.predict(test_ds).predictions.argmax(axis=1)
results.append(evaluate("DistilBERT Fine-tuned", y_bert_test, y_pred_bert))

# %% [markdown]
# ## 6. Zero-shot / LLM Baseline (via Sentence-BERT)

# %%
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression as LR_sk

sbert = SentenceTransformer("all-MiniLM-L6-v2")

# Use 2000 train samples for speed
n = 2000
print("Encoding training samples with SBERT...")
X_sbert_train = sbert.encode(X_train_raw[:n], batch_size=64, show_progress_bar=True)
X_sbert_test = sbert.encode(X_test_raw[:500], batch_size=64, show_progress_bar=True)

sbert_clf = LR_sk(max_iter=500, C=1.0, class_weight="balanced")
sbert_clf.fit(X_sbert_train, y_train[:n])
y_pred_sbert = sbert_clf.predict(X_sbert_test)
results.append(evaluate("Sentence-BERT + LR", y_test[:500], y_pred_sbert))
joblib.dump(sbert_clf, "../models/sbert_lr_clf.pkl")

# %% [markdown]
# ## 7. Model Comparison

# %%
results_df = pd.DataFrame(results).sort_values("accuracy", ascending=False)
print("\n" + "="*60)
print("MODEL COMPARISON SUMMARY")
print("="*60)
print(results_df.to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(12, 5))
x = range(len(results_df))
ax.bar(x, results_df["accuracy"], alpha=0.8, label="Accuracy", color="#3498db")
ax.bar(x, results_df["f1_weighted"], alpha=0.8, label="Weighted F1", color="#e74c3c", width=0.4)
ax.set_xticks(list(x))
ax.set_xticklabels(results_df["model"], rotation=25, ha="right", fontsize=9)
ax.set_ylim(0, 1)
ax.set_title("Supervised Learning — Model Comparison")
ax.legend()
plt.tight_layout()
plt.savefig("../data/04_model_comparison.png", dpi=150)
plt.show()
results_df.to_csv("../data/04_model_comparison.csv", index=False)

# %% [markdown]
# ## 8. Error Analysis

# %%
# Analyse errors from best classical model (LR)
error_mask = y_pred_lr != y_test
error_df = pd.DataFrame({
    "review": [X_test_raw[i] for i in range(len(X_test_raw))],
    "true": y_test + 1,
    "pred": y_pred_lr + 1,
})
errors = error_df[error_mask].copy()
errors["error_type"] = errors.apply(lambda r: "over" if r["pred"] > r["true"] else "under", axis=1)

print(f"\nTotal errors: {len(errors)} / {len(y_test)} ({len(errors)/len(y_test)*100:.1f}%)")
print("\nMost common error pairs (true → pred):")
print(errors.groupby(["true", "pred"]).size().sort_values(ascending=False).head(10))

# %%
# Show examples of hard errors (off by 2+)
big_errors = errors[abs(errors["true"] - errors["pred"]) >= 2]
print(f"\nLarge errors (off by ≥2 stars): {len(big_errors)}")
print("\nSample hard errors:")
for _, row in big_errors.sample(min(3, len(big_errors)), random_state=42).iterrows():
    print(f"  True: {row['true']}★  Pred: {row['pred']}★")
    print(f"  Text: {row['review'][:200]}")
    print()

# %% [markdown]
# ## 9. Explainability (LIME)

# %%
from lime.lime_text import LimeTextExplainer

explainer = LimeTextExplainer(class_names=["1★","2★","3★","4★","5★"])

# Explain a few test samples
for i in range(3):
    sample_text = X_test_raw[i]
    exp = explainer.explain_instance(
        sample_text,
        lr_pipe.predict_proba,
        num_features=10,
        num_samples=200,
    )
    print(f"\nSample {i+1} — True: {y_test[i]+1}★  Pred: {y_pred_lr[i]+1}★")
    print("Top features:", exp.as_list()[:5])

print("\nFor interactive LIME explanation, use: exp.show_in_notebook()")
print("Saved model and results in ../models/ and ../data/")

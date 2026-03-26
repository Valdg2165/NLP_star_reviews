"""
Data loading and merging utilities for the insurance reviews dataset.
"""

import glob
import os
import pandas as pd
import numpy as np


DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "Traduction avis clients")
PROCESSED_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "reviews_full.parquet")


def load_raw_data(data_dir: str = DATA_DIR, cache: bool = True) -> pd.DataFrame:
    """Load and concatenate all xlsx files into one DataFrame."""
    cache_path = os.path.join(os.path.dirname(__file__), "..", "data", "reviews_raw.parquet")
    if cache and os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    files = sorted(glob.glob(os.path.join(data_dir, "*.xlsx")))
    if not files:
        raise FileNotFoundError(f"No xlsx files found in {data_dir}")

    dfs = []
    for f in files:
        df = pd.read_excel(f)
        df["source_file"] = os.path.basename(f)
        dfs.append(df)

    full = pd.concat(dfs, ignore_index=True)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    full.to_parquet(cache_path, index=False)
    print(f"Loaded {len(full):,} reviews from {len(files)} files.")
    return full


def load_processed_data(path: str = PROCESSED_PATH) -> pd.DataFrame:
    """Load the cleaned/processed dataset."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Processed data not found at {path}. "
            "Please run notebook 01_exploration_cleaning first."
        )
    return pd.read_parquet(path)


def get_sentiment_label(note: float) -> str:
    """Map a star rating to a 3-class sentiment label."""
    if note <= 2:
        return "negative"
    elif note == 3:
        return "neutral"
    else:
        return "positive"


def add_sentiment_column(df: pd.DataFrame, note_col: str = "note") -> pd.DataFrame:
    """Add a string sentiment label column."""
    df = df.copy()
    df["sentiment"] = df[note_col].apply(get_sentiment_label)
    return df


def get_category_mapping() -> dict:
    """Keyword-based heuristic category mapping for zero-shot fallback."""
    return {
        "Pricing": ["price", "cost", "expensive", "cheap", "premium", "rate", "fee", "afford"],
        "Coverage": ["cover", "coverage", "policy", "claim", "reimburse", "protect", "benefit"],
        "Customer Service": ["service", "agent", "advisor", "staff", "help", "support", "call", "phone", "respond"],
        "Claims Processing": ["claim", "process", "delay", "refund", "compensat", "damage", "accident", "repair"],
        "Enrollment": ["enroll", "sign up", "subscrib", "join", "register", "apply", "application"],
        "Cancellation": ["cancel", "terminat", "end", "quit", "withdraw", "stop"],
    }


def summary_stats(df: pd.DataFrame) -> dict:
    """Return a dict of key summary statistics."""
    return {
        "total_reviews": len(df),
        "unique_insurers": df["assureur"].nunique(),
        "unique_products": df["produit"].nunique(),
        "note_distribution": df["note"].value_counts().sort_index().to_dict(),
        "avg_rating": df["note"].mean(),
        "avg_review_length": df["avis_en"].dropna().str.split().str.len().mean(),
    }

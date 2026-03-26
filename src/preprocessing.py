"""
Text preprocessing utilities for insurance review NLP pipeline.
"""

import re
import string
import unicodedata
from typing import List, Optional

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download required NLTK data once
for pkg in ["punkt", "stopwords", "wordnet", "averaged_perceptron_tagger"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}" if pkg == "punkt" else f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

STOP_WORDS_EN = set(stopwords.words("english"))
STOP_WORDS_FR = set(stopwords.words("french"))
_LEMMATIZER = None

def _get_lemmatizer():
    global _LEMMATIZER
    if _LEMMATIZER is None:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        _LEMMATIZER = WordNetLemmatizer()
    return _LEMMATIZER


def normalize_unicode(text: str) -> str:
    """Replace broken unicode / mojibake artifacts."""
    if not isinstance(text, str):
        return ""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def basic_clean(text: str, lower: bool = True) -> str:
    """Minimal cleaning: lower-case, strip HTML, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)         # HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text) # URLs
    text = re.sub(r"\s+", " ", text)               # collapse whitespace
    text = text.strip()
    if lower:
        text = text.lower()
    return text


def remove_punctuation(text: str) -> str:
    return text.translate(str.maketrans("", "", string.punctuation))


def tokenize(text: str) -> List[str]:
    return word_tokenize(text)


def remove_stopwords(tokens: List[str], lang: str = "english") -> List[str]:
    sw = STOP_WORDS_EN if lang == "english" else STOP_WORDS_FR
    return [t for t in tokens if t not in sw and len(t) > 1]


def lemmatize(tokens: List[str]) -> List[str]:
    lem = _get_lemmatizer()
    return [lem.lemmatize(t) for t in tokens]


def full_preprocess(text: str, lang: str = "english", lemmatize_flag: bool = True) -> str:
    """
    Full preprocessing pipeline:
      normalize → clean → remove punctuation → tokenize → remove stopwords → lemmatize
    Returns a single cleaned string.
    """
    text = normalize_unicode(text)
    text = basic_clean(text)
    text = remove_punctuation(text)
    tokens = tokenize(text)
    tokens = [t for t in tokens if t.isalpha()]
    tokens = remove_stopwords(tokens, lang=lang)
    if lemmatize_flag:
        tokens = lemmatize(tokens)
    return " ".join(tokens)


def spell_correct_batch(texts: List[str], max_per_word: int = 1) -> List[str]:
    """
    Lightweight spelling correction using pyspellchecker.
    Only corrects words that are clearly misspelled.
    """
    try:
        from spellchecker import SpellChecker
        spell = SpellChecker()
        corrected = []
        for text in texts:
            words = text.split()
            fixed = []
            misspelled = spell.unknown(words)
            for w in words:
                if w in misspelled:
                    correction = spell.correction(w)
                    fixed.append(correction if correction else w)
                else:
                    fixed.append(w)
            corrected.append(" ".join(fixed))
        return corrected
    except ImportError:
        print("pyspellchecker not installed. Skipping spell correction.")
        return texts


def get_ngrams(tokens: List[str], n: int = 2) -> List[str]:
    """Return n-grams as underscore-joined strings."""
    return ["_".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


def preprocess_dataframe(df, text_col: str = "avis_en", lang: str = "english") -> "pd.DataFrame":
    """
    Apply full_preprocess to a DataFrame column.
    Returns the df with a new 'text_clean' column.
    """
    import pandas as pd
    df = df.copy()
    df["text_clean"] = df[text_col].fillna("").apply(
        lambda t: full_preprocess(t, lang=lang)
    )
    df["text_length"] = df[text_col].fillna("").str.split().str.len()
    return df

"""
Preprocessing Pipeline
Cleans and tokenizes text data for Word2Vec training.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from typing import List

# Download required NLTK data
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """
    Cleans a single text string:
    - Lowercase
    - Remove URLs
    - Remove special characters, digits, punctuation
    - Collapse whitespace

    Args:
        text: Raw text string.

    Returns:
        Cleaned text string.
    """
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)  # Remove URLs
    text = re.sub(r"[^a-z\s]", "", text)  # Keep only letters and spaces
    text = re.sub(r"\s+", " ", text).strip()  # Collapse whitespace
    return text


def tokenize(text: str) -> List[str]:
    """
    Tokenizes cleaned text into a list of words, removing stopwords
    and tokens shorter than 2 characters.

    Args:
        text: Cleaned text string.

    Returns:
        List of tokens.
    """
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) >= 2]
    return tokens


def preprocess_texts(texts, verbose: bool = True) -> List[List[str]]:
    """
    Full preprocessing pipeline: clean + tokenize for a list/Series of texts.

    Args:
        texts: Iterable of raw text strings (e.g., a pandas Series).
        verbose: Whether to print progress updates.

    Returns:
        List of tokenized sentences (List[List[str]]).
    """
    total = len(texts)
    tokenized_sentences = []

    for i, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            continue
        cleaned = clean_text(text)
        tokens = tokenize(cleaned)
        if tokens:  # Only keep non-empty token lists
            tokenized_sentences.append(tokens)

        if verbose and (i + 1) % 20000 == 0:
            print(f"[INFO] Preprocessed {i + 1}/{total} documents...")

    if verbose:
        print(f"[INFO] Preprocessing complete. {len(tokenized_sentences)} sentences retained.")
        # Show vocabulary stats
        all_words = [w for s in tokenized_sentences for w in s]
        vocab = set(all_words)
        print(f"[INFO] Total tokens: {len(all_words):,}")
        print(f"[INFO] Unique vocabulary: {len(vocab):,}")

    return tokenized_sentences


if __name__ == "__main__":
    # Quick test
    sample = [
        "The stock market rallied 5% on Tuesday!",
        "President Obama visits Japan for G7 summit.",
        "Apple releases new iPhone 15 with USB-C.",
    ]
    result = preprocess_texts(sample)
    for tokens in result:
        print(tokens)

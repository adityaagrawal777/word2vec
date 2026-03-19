"""
Word2Vec Model Training
Trains a Word2Vec model using gensim on preprocessed tokenized sentences.
"""

import os
from gensim.models import Word2Vec
from typing import List


def train_word2vec(
    tokenized_sentences: List[List[str]],
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 5,
    workers: int = 4,
    epochs: int = 10,
    sg: int = 1,  # 1 = Skip-Gram, 0 = CBOW
    save_path: str = "models/word2vec.model",
) -> Word2Vec:
    """
    Trains a Word2Vec model on tokenized sentences.

    Args:
        tokenized_sentences: List of tokenized sentences (List[List[str]]).
        vector_size: Dimensionality of word vectors.
        window: Maximum distance between current and predicted word.
        min_count: Ignores words with total frequency lower than this.
        workers: Number of worker threads for training.
        epochs: Number of training iterations over the corpus.
        sg: Training algorithm. 1 for Skip-Gram, 0 for CBOW.
        save_path: Path to save the trained model.

    Returns:
        Trained Word2Vec model.
    """
    algo_name = "Skip-Gram" if sg == 1 else "CBOW"
    print(f"\n{'='*60}")
    print(f"  Word2Vec Training Configuration")
    print(f"{'='*60}")
    print(f"  Algorithm     : {algo_name}")
    print(f"  Vector Size   : {vector_size}")
    print(f"  Window Size   : {window}")
    print(f"  Min Count     : {min_count}")
    print(f"  Epochs        : {epochs}")
    print(f"  Workers       : {workers}")
    print(f"  Training Data : {len(tokenized_sentences):,} sentences")
    print(f"{'='*60}\n")

    print("[INFO] Building vocabulary...")
    model = Word2Vec(
        sentences=tokenized_sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        epochs=epochs,
        sg=sg,
    )

    vocab_size = len(model.wv)
    print(f"[INFO] Training complete!")
    print(f"[INFO] Vocabulary size: {vocab_size:,} words")

    # Save the model
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print(f"[INFO] Model saved to: {save_path}")

    return model


def load_model(model_path: str = "models/word2vec.model") -> Word2Vec:
    """
    Loads a previously trained Word2Vec model from disk.

    Args:
        model_path: Path to the saved model.

    Returns:
        Loaded Word2Vec model.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Train the model first.")

    model = Word2Vec.load(model_path)
    print(f"[INFO] Model loaded from: {model_path}")
    print(f"[INFO] Vocabulary size: {len(model.wv):,} words")
    return model

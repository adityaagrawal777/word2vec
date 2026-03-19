"""
Main Pipeline Orchestrator
Runs the full Word2Vec pipeline: Ingest → Preprocess → Train → Inference
"""

import os
import sys
import argparse

# Ensure project root is on the path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.data_ingestion import download_dataset, load_dataset
from src.preprocessing import preprocess_texts
from src.train import train_word2vec, load_model
from src.inference import run_demo, interactive_mode


MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "word2vec.model")


def run_pipeline(skip_training: bool = False, demo_mode: bool = False):
    """
    Runs the complete Word2Vec pipeline.

    Args:
        skip_training: If True and model exists, skip to inference.
        demo_mode: If True, run demo instead of interactive mode.
    """
    print("\n" + "=" * 60)
    print("  Word2Vec: Semantic Search & Word Relationships")
    print("  Full Pipeline")
    print("=" * 60 + "\n")

    # ── Step 1: Check if we can skip to inference ──
    if skip_training and os.path.exists(MODEL_PATH):
        print("[INFO] Model already exists. Skipping training.")
        model = load_model(MODEL_PATH)
    else:
        # ── Step 2: Data Ingestion ──
        print("\n" + "─" * 40)
        print("  Step 1/3: Data Ingestion")
        print("─" * 40)
        dataset_path = download_dataset()
        df = load_dataset(dataset_path)

        # ── Step 3: Preprocessing ──
        print("\n" + "─" * 40)
        print("  Step 2/3: Preprocessing")
        print("─" * 40)
        tokenized_sentences = preprocess_texts(df["text"])

        # ── Step 4: Model Training ──
        print("\n" + "─" * 40)
        print("  Step 3/3: Model Training")
        print("─" * 40)
        model = train_word2vec(
            tokenized_sentences,
            vector_size=100,
            window=5,
            min_count=5,
            workers=4,
            epochs=10,
            sg=1,  # Skip-Gram
            save_path=MODEL_PATH,
        )

    # ── Step 5: Inference ──
    if demo_mode:
        run_demo(model)
    else:
        run_demo(model)  # Always show demo first
        print("\n  Entering interactive mode...\n")
        interactive_mode(model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Word2Vec Semantic Search Pipeline"
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip training if model already exists",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo mode only (no interactive prompt)",
    )
    args = parser.parse_args()

    run_pipeline(skip_training=args.skip_training, demo_mode=args.demo)

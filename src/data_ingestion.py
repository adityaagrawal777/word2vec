"""
Data Ingestion Module
Downloads the AG News dataset from Kaggle and loads it into a Pandas DataFrame.
"""

import os
import pandas as pd
import kagglehub


def download_dataset(dest_dir: str = "data") -> str:
    """
    Downloads the AG News dataset using kagglehub.

    Args:
        dest_dir: Local directory to note as data location.

    Returns:
        Path to the downloaded dataset directory.
    """
    print("[INFO] Downloading AG News dataset from Kaggle...")
    path = kagglehub.dataset_download("amananandrai/ag-news-classification-dataset")
    print(f"[INFO] Dataset downloaded to: {path}")
    return path


def load_dataset(dataset_path: str) -> pd.DataFrame:
    """
    Loads the AG News CSV into a Pandas DataFrame.

    Args:
        dataset_path: Path to the dataset directory from kagglehub.

    Returns:
        DataFrame with columns: label, title, description.
    """
    # AG News CSV has columns: Class Index, Title, Description
    # Try to find the training CSV
    csv_candidates = ["train.csv", "ag_news_csv/train.csv"]

    csv_path = None
    for candidate in csv_candidates:
        full_path = os.path.join(dataset_path, candidate)
        if os.path.exists(full_path):
            csv_path = full_path
            break

    if csv_path is None:
        # Search recursively for any CSV file
        for root, dirs, files in os.walk(dataset_path):
            for f in files:
                if f.endswith(".csv") and "train" in f.lower():
                    csv_path = os.path.join(root, f)
                    break
            if csv_path:
                break

    if csv_path is None:
        raise FileNotFoundError(
            f"Could not find training CSV in {dataset_path}. "
            f"Contents: {os.listdir(dataset_path)}"
        )

    print(f"[INFO] Loading dataset from: {csv_path}")
    df = pd.read_csv(
        csv_path,
        header=None,
        names=["label", "title", "description"],
    )

    # Combine title and description for richer text
    df["text"] = df["title"].fillna("") + " " + df["description"].fillna("")
    df["text"] = df["text"].str.strip()

    print(f"[INFO] Loaded {len(df)} records.")
    print(f"[INFO] Label distribution:\n{df['label'].value_counts().to_string()}")
    return df


if __name__ == "__main__":
    path = download_dataset()
    df = load_dataset(path)
    print(df.head())

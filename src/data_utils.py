"""
data_utils.py

Helper module for loading and preparing the Brain GSE50161 dataset.
Provides a simple function to load the dataset and separate features and labels.
"""

from pathlib import Path
import pandas as pd


def load_dataset(data_path=None):
    """
    Loads the Brain GSE50161 dataset and separates expression features from class labels.

    Parameters
    ----------
    data_path : str or Path, optional
        Path to the Brain_GSE50161.csv file. If None, checks standard relative paths.

    Returns
    -------
    X : pd.DataFrame
        Numerical gene-expression features (54,675 probe sets across 130 samples).
    y : pd.Series
        Original histological class labels (e.g., ependymoma, glioblastoma, etc.).
    """
    if data_path is None:
        candidate_paths = [
            Path("data/raw/Brain_GSE50161.csv"),
            Path("../data/raw/Brain_GSE50161.csv"),
            Path("Brain_GSE50161.csv"),
            Path("../Brain_GSE50161.csv"),
        ]
        for p in candidate_paths:
            if p.exists():
                data_path = p
                break

    if data_path is None or not Path(data_path).exists():
        raise FileNotFoundError(f"Dataset file not found at: {data_path}")

    df = pd.read_csv(data_path)

    sample_col = "samples"
    target_col = "type"

    feature_cols = [c for c in df.columns if c not in [sample_col, target_col]]

    X = df[feature_cols]
    y = df[target_col]

    return X, y

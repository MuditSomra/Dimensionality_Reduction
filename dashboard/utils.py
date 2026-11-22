"""
utils.py

Helper utilities, cached data loaders, and visual constants for the
Streamlit interactive research dashboard.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA

# Consistent Color Palettes across the Dashboard
CLASS_COLORS = {
    "ependymoma": "#2ca02c",             # Forest Green
    "glioblastoma": "#d62728",           # Crimson Red
    "medulloblastoma": "#1f77b4",        # Steel Blue
    "pilocytic_astrocytoma": "#ff7f0e",  # Amber Orange
    "normal": "#9467bd"                  # Amethyst Purple
}

METHOD_COLORS = {
    "All-Features Baseline": "#2c3e50",     # Dark Slate
    "Baseline A (Original Scale)": "#2c3e50",
    "PCA 95% Variance": "#e74c3c",          # Coral Red
    "PCA Scree Elbow": "#3498db",           # Sky Blue
    "PCA Parallel Analysis": "#27ae60",     # Emerald Green
    "Participation Ratio": "#d95f02",       # Rust Orange
    "Levina-Bickel MLE": "#2e8b57",         # Sea Green
    "TwoNN": "#4682b4"                      # Steel Blue
}


def get_project_root() -> Path:
    """Returns the absolute Path to the project root directory."""
    # This file is in <root>/dashboard/utils.py
    return Path(__file__).resolve().parent.parent


@st.cache_data
def load_all_results_data():
    """
    Loads all precomputed experimental results from the results/ directory.
    Cached across user interactions for instant UI response.
    """
    root = get_project_root()
    results_dir = root / "results"

    data = {
        "baseline_metrics": pd.read_csv(results_dir / "baseline_metrics.csv"),
        "pca_variance": pd.read_csv(results_dir / "pca_variance.csv"),
        "pca_reconstruction": pd.read_csv(results_dir / "pca_reconstruction.csv"),
        "component_selection": pd.read_csv(results_dir / "component_selection.csv"),
        "pca_classification_metrics": pd.read_csv(results_dir / "pca_classification_metrics.csv"),
        "pca_classification_predictions": pd.read_csv(results_dir / "pca_classification_predictions.csv"),
        "pca_convergence_sensitivity": pd.read_csv(results_dir / "pca_convergence_sensitivity.csv"),
        "intrinsic_dimensionality": pd.read_csv(results_dir / "intrinsic_dimensionality.csv"),
        "intrinsic_dimensionality_sensitivity": pd.read_csv(results_dir / "intrinsic_dimensionality_sensitivity.csv")
    }
    return data


@st.cache_data
def load_dataset_cached():
    """
    Loads the Brain_GSE50161 dataset using src.data_utils.load_dataset.
    Cached so the ~120 MB CSV is parsed only once per Streamlit server session.
    """
    root = get_project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from src.data_utils import load_dataset
    csv_path = root / "Brain_GSE50161.csv"
    if not csv_path.exists():
        csv_path = root / "data" / "raw" / "Brain_GSE50161.csv"

    X, y = load_dataset(csv_path)
    return X, y


@st.cache_data
def compute_pca_scores_cached():
    """
    Computes and caches the full 129-component PCA scores for interactive 2D/3D projections.
    """
    X, y = load_dataset_cached()
    pca = PCA(n_components=129, svd_solver="full", random_state=42)
    X_pca = pca.fit_transform(X.values)

    # Build DataFrame with sample indices and labels
    cols = [f"PC{i+1}" for i in range(129)]
    pca_df = pd.DataFrame(X_pca, columns=cols, index=X.index)
    pca_df["type"] = y.values
    return pca_df

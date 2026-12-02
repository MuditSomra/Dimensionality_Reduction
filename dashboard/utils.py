"""
utils.py

Helper utilities, cached data loaders, session state management,
and visual constants for the Biomedical PCA Lab application.
"""

from pathlib import Path
import sys
from typing import Dict, Tuple
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA

# -----------------------------------------------------------------------------
# Color Palettes & Visual Constants
# -----------------------------------------------------------------------------
# Accessible, distinct palette for tissue classes
CLASS_COLORS = {
    "ependymoma": "#10B981",             # Emerald Green
    "glioblastoma": "#EF4444",           # Crimson Red
    "medulloblastoma": "#2563EB",        # Royal Blue
    "pilocytic_astrocytoma": "#F59E0B",  # Amber Warm
    "normal": "#8B5CF6"                  # Violet Purple
}

# Distinguishable palette for models and methods
METHOD_COLORS = {
    "All-Features Baseline": "#0F172A",       # Slate 900
    "Baseline A (Original Scale)": "#0F172A", # Slate 900
    "Baseline B (Standardized)": "#475569",   # Slate 600
    "PCA 95% Variance": "#2563EB",            # Royal Blue
    "PCA Parallel Analysis": "#0D9488",       # Teal
    "PCA Scree Elbow": "#F59E0B",             # Amber
    "Participation Ratio": "#6366F1",         # Indigo
    "Levina-Bickel MLE": "#10B981",           # Emerald
    "TwoNN": "#EC4899"                        # Pink
}

# Theme tokens
THEME_COLORS = {
    "primary": "#2563EB",
    "secondary": "#0D9488",
    "background": "#F8FAFC",
    "card_bg": "#FFFFFF",
    "border": "#E2E8F0",
    "text_primary": "#0F172A",
    "text_muted": "#64748B"
}


def get_project_root() -> Path:
    """Returns the absolute Path to the project root directory."""
    return Path(__file__).resolve().parent.parent


def init_session_state():
    """Initializes session state defaults for navigation and interactive controls."""
    if "nav_group" not in st.session_state:
        st.session_state["nav_group"] = "Research Lab"
    if "lab_page" not in st.session_state:
        st.session_state["lab_page"] = "Dataset Explorer"
    if "explained_page" not in st.session_state:
        st.session_state["explained_page"] = "Research Problem"
    if "k_pca" not in st.session_state:
        st.session_state["k_pca"] = 14
    if "explanation_mode" not in st.session_state:
        st.session_state["explanation_mode"] = "Simple (Intuitive)"


@st.cache_data
def load_all_results_data() -> Dict[str, pd.DataFrame]:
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
        "intrinsic_dimensionality_sensitivity": pd.read_csv(results_dir / "intrinsic_dimensionality_sensitivity.csv"),
        "fixed_k_classification": pd.read_csv(results_dir / "fixed_k_classification_metrics.csv") if (results_dir / "fixed_k_classification_metrics.csv").exists() else pd.DataFrame()
    }
    return data


@st.cache_data
def load_dataset_cached() -> Tuple[pd.DataFrame, pd.Series]:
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
def compute_pca_scores_cached() -> pd.DataFrame:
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

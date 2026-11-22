"""
test_app.py

Automated runtime testing suite for the Biomedical Data Reduction Dashboard.
Tests data loaders, result file integrity, and all 7 Streamlit pages using AppTest.
"""

import sys
from pathlib import Path
import pandas as pd
import pytest

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from dashboard.utils import (
    load_all_results_data,
    load_dataset_cached,
    compute_pca_scores_cached,
    CLASS_COLORS,
    METHOD_COLORS
)


def test_results_csv_files_exist_and_non_empty():
    """Verify that all 9 precomputed experimental CSV files exist and are populated."""
    results_dir = project_root / "results"
    required_files = [
        "baseline_metrics.csv",
        "pca_variance.csv",
        "pca_reconstruction.csv",
        "component_selection.csv",
        "pca_classification_metrics.csv",
        "pca_classification_predictions.csv",
        "pca_convergence_sensitivity.csv",
        "intrinsic_dimensionality.csv",
        "intrinsic_dimensionality_sensitivity.csv"
    ]
    for filename in required_files:
        p = results_dir / filename
        assert p.exists(), f"Missing required file: {filename}"
        df = pd.read_csv(p)
        assert not df.empty, f"File is empty: {filename}"
        assert len(df) > 0, f"No rows in file: {filename}"


def test_cached_dataset_loading():
    """Verify that the dataset loader loads the 130 samples and 54,675 probe features."""
    X, y = load_dataset_cached()
    assert X.shape == (130, 54675), f"Unexpected feature matrix shape: {X.shape}"
    assert y.shape == (130,), f"Unexpected label series shape: {y.shape}"
    assert y.nunique() == 5, f"Expected 5 tissue categories, got {y.nunique()}"


def test_pca_scores_computation():
    """Verify that PCA scores are computed correctly for all 129 components."""
    pca_df = compute_pca_scores_cached()
    assert pca_df.shape == (130, 130), f"Expected 130 samples and 130 columns (129 PCs + 'type'), got {pca_df.shape}"
    assert "PC1" in pca_df.columns
    assert "PC129" in pca_df.columns
    assert "type" in pca_df.columns


def test_variance_milestones_derivation():
    """Verify that variance milestones derived from pca_variance.csv match verified numbers."""
    pca_var = pd.read_csv(project_root / "results" / "pca_variance.csv")
    pc50 = int(pca_var[pca_var["cumulative_explained_variance"] >= 0.50].iloc[0]["component"])
    pc70 = int(pca_var[pca_var["cumulative_explained_variance"] >= 0.70].iloc[0]["component"])
    pc80 = int(pca_var[pca_var["cumulative_explained_variance"] >= 0.80].iloc[0]["component"])
    pc90 = int(pca_var[pca_var["cumulative_explained_variance"] >= 0.90].iloc[0]["component"])
    pc95 = int(pca_var[pca_var["cumulative_explained_variance"] >= 0.95].iloc[0]["component"])

    assert pc50 == 5, f"Expected PC5 for 50%, got {pc50}"
    assert pc70 == 16, f"Expected PC16 for 70%, got {pc70}"
    assert pc80 == 31, f"Expected PC31 for 80%, got {pc80}"
    assert pc90 == 60, f"Expected PC60 for 90%, got {pc90}"
    assert pc95 == 85, f"Expected PC85 for 95%, got {pc95}"


def test_streamlit_apptest_all_pages():
    """Run an automated smoke test across all 7 pages of the Streamlit application using AppTest."""
    from streamlit.testing.v1 import AppTest

    # Use a 30-second timeout to allow initial in-memory loading of the 120MB dataset
    at = AppTest.from_file(str(project_root / "dashboard" / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Exception on Page 1: {at.exception}"

    # Page 2: Data Exploration
    at.sidebar.radio[0].set_value("📊 2. Data Exploration").run()
    assert not at.exception, f"Exception on Page 2: {at.exception}"

    # Page 3: PCA Analysis
    at.sidebar.radio[0].set_value("📉 3. PCA Analysis").run()
    assert not at.exception, f"Exception on Page 3: {at.exception}"

    # Test component slider on Page 3
    if len(at.slider) > 0:
        at.slider[0].set_value(60).run()
        assert not at.exception, f"Exception after slider interaction: {at.exception}"

    # Page 4: Component Selection
    at.sidebar.radio[0].set_value("🎯 4. Component Selection").run()
    assert not at.exception, f"Exception on Page 4: {at.exception}"

    # Page 5: Classification Results
    at.sidebar.radio[0].set_value("🏆 5. Classification Results").run()
    assert not at.exception, f"Exception on Page 5: {at.exception}"

    # Test model selectbox on Page 5
    if len(at.selectbox) > 0:
        at.selectbox[0].set_value("PCA Scree Elbow").run()
        assert not at.exception, f"Exception on Page 5 model selection: {at.exception}"

    # Page 6: Intrinsic Dimensionality
    at.sidebar.radio[0].set_value("📐 6. Intrinsic Dimensionality").run()
    assert not at.exception, f"Exception on Page 6: {at.exception}"

    # Page 7: Conclusions & Limitations
    at.sidebar.radio[0].set_value("📋 7. Conclusions & Limitations").run()
    assert not at.exception, f"Exception on Page 7: {at.exception}"

    print("All 7 Streamlit pages passed automated smoke tests with 0 exceptions!")


if __name__ == "__main__":
    print("Running automated test suite for dashboard...")
    test_results_csv_files_exist_and_non_empty()
    print("  [PASS] Results CSV files exist and verified.")
    test_cached_dataset_loading()
    print("  [PASS] Cached dataset loading verified.")
    test_pca_scores_computation()
    print("  [PASS] PCA scores computation verified.")
    test_variance_milestones_derivation()
    print("  [PASS] Variance milestones derivation verified.")
    test_streamlit_apptest_all_pages()
    print("  [PASS] All 7 Streamlit pages tested via AppTest with 0 exceptions.")
    print("All tests PASSED successfully!")

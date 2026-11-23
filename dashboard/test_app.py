"""
test_app.py

Automated testing suite for the Biomedical PCA Lab application.
Tests data loaders, result file integrity, numerical scientific consistency,
all 8 navigation pages across both groups, and interactive controls using Streamlit's AppTest.
"""

from pathlib import Path
import sys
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
    """Verify that all 9 precomputed experimental CSV files exist and are non-empty."""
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


def test_scientific_numerical_consistency():
    """Verify exact numerical consistency of validated experimental metrics."""
    res = load_all_results_data()

    # Baseline metrics (Model A)
    b_df = res["baseline_metrics"]
    b_sub = b_df[b_df["model"] == "Baseline A (Original Scale)"]
    b_bal_acc = b_sub["balanced_accuracy"].mean()
    b_acc = b_sub["accuracy"].mean()
    assert round(b_bal_acc, 4) == 0.9665, f"Expected Baseline balanced acc 0.9665, got {b_bal_acc}"
    assert round(b_acc, 4) == 0.9692, f"Expected Baseline overall acc 0.9692, got {b_acc}"

    # PCA classification metrics
    c_df = res["pca_classification_metrics"]
    pca_means = c_df.groupby("method").agg({
        "balanced_accuracy": "mean",
        "accuracy": "mean",
        "n_components": "mean"
    })

    # PCA 95% Variance
    pca_95_bal = pca_means.loc["PCA 95% Variance", "balanced_accuracy"]
    pca_95_k = pca_means.loc["PCA 95% Variance", "n_components"]
    assert round(pca_95_bal, 4) == 0.9665, f"Expected PCA 95% balanced acc 0.9665, got {pca_95_bal}"
    assert round(pca_95_k, 1) == 69.4, f"Expected PCA 95% fold k mean 69.4, got {pca_95_k}"

    # PCA Scree Elbow
    elbow_bal = pca_means.loc["PCA Scree Elbow", "balanced_accuracy"]
    elbow_k = pca_means.loc["PCA Scree Elbow", "n_components"]
    assert round(elbow_bal, 4) == 0.9257, f"Expected Elbow balanced acc 0.9257, got {elbow_bal}"
    assert round(elbow_k, 1) == 13.6, f"Expected Elbow fold k mean 13.6, got {elbow_k}"

    # PCA Parallel Analysis
    pa_bal = pca_means.loc["PCA Parallel Analysis", "balanced_accuracy"]
    pa_k = pca_means.loc["PCA Parallel Analysis", "n_components"]
    assert round(pa_bal, 4) == 0.9181, f"Expected Parallel Analysis balanced acc 0.9181, got {pa_bal}"
    assert round(pa_k, 1) == 14.4, f"Expected Parallel Analysis fold k mean 14.4, got {pa_k}"

    # Full data reference component counts
    sel_df = res["component_selection"].set_index("method")
    assert sel_df.loc["95% Variance", "n_components"] == 85
    assert sel_df.loc["Scree Elbow", "n_components"] == 14
    assert sel_df.loc["Parallel Analysis", "n_components"] == 17

    # Reconstruction evaluated points
    rec_df = res["pca_reconstruction"]
    evaluated_k = set(rec_df["n_components"].tolist())
    assert evaluated_k == {2, 5, 10, 20, 30, 50, 75, 100, 129}


def test_research_lab_pages_and_interactions():
    """Test all 3 pages of the Research Lab group using Streamlit AppTest."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(project_root / "dashboard" / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception, f"Exception on initial load: {at.exception}"

    # 1. Dataset Explorer (Default page)
    assert "Research Lab" in at.sidebar.radio[0].value
    assert "Dataset Explorer" in at.sidebar.radio[1].value

    # 2. PCA Playground
    at.sidebar.radio[1].set_value("PCA Playground").run(timeout=30)
    assert not at.exception, f"Exception on PCA Playground: {at.exception}"

    # Test quick buttons
    # Button 0: Scree Elbow (k=14)
    if len(at.button) >= 3:
        at.button[0].click().run(timeout=30)
        assert not at.exception
        # Button 1: Parallel Analysis (k=17)
        at.button[1].click().run(timeout=30)
        assert not at.exception
        # Button 2: 95% Variance (k=85)
        at.button[2].click().run(timeout=30)
        assert not at.exception

    # Test slider interaction
    if len(at.slider) > 0:
        at.slider[0].set_value(60).run(timeout=30)
        assert not at.exception, f"Exception on slider interaction: {at.exception}"

    # 3. Classification Results
    at.sidebar.radio[1].set_value("Classification Results").run(timeout=30)
    assert not at.exception, f"Exception on Classification Results: {at.exception}"

    # Test metric selectbox
    if len(at.main.selectbox) > 0:
        at.main.selectbox[0].set_value("Overall Accuracy").run(timeout=30)
        assert not at.exception, f"Exception on metric selectbox: {at.exception}"
        at.main.selectbox[0].set_value("Macro F1-Score").run(timeout=30)
        assert not at.exception


def test_research_explained_pages_and_interactions():
    """Test all 5 pages of the Research Explained group using Streamlit AppTest."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(project_root / "dashboard" / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception

    # Switch to Research Explained
    at.sidebar.radio[0].set_value("Research Explained").run(timeout=30)
    assert not at.exception, f"Exception switching to Research Explained: {at.exception}"

    # 1. Research Problem
    assert "Research Problem" in at.sidebar.radio[1].value

    # 2. Dataset & Methodology
    at.sidebar.radio[1].set_value("Dataset & Methodology").run(timeout=30)
    assert not at.exception, f"Exception on Dataset & Methodology: {at.exception}"

    # 3. Understanding Graphs
    at.sidebar.radio[1].set_value("Understanding Graphs").run(timeout=30)
    assert not at.exception, f"Exception on Understanding Graphs: {at.exception}"

    # Test Simple/Technical toggle in main view
    if len(at.main.radio) > 0:
        at.main.radio[0].set_value("Technical (Methodological)").run(timeout=30)
        assert not at.exception, f"Exception on technical toggle: {at.exception}"

    # Test graph gallery dropdown in main view
    if len(at.main.selectbox) > 0:
        at.main.selectbox[0].set_value("3. Cumulative Explained Variance Curve").run(timeout=30)
        assert not at.exception
        at.main.selectbox[0].set_value("6. Cross-Validation Classification Benchmark").run(timeout=30)
        assert not at.exception

    # 4. Experiments & Discoveries
    at.sidebar.radio[1].set_value("Experiments & Discoveries").run(timeout=30)
    assert not at.exception, f"Exception on Experiments & Discoveries: {at.exception}"

    # 5. Conclusions & Limitations
    at.sidebar.radio[1].set_value("Conclusions & Limitations").run(timeout=30)
    assert not at.exception, f"Exception on Conclusions & Limitations: {at.exception}"


def test_missing_file_handling():
    """Verify that attempting to load a non-existent dataset file raises FileNotFoundError."""
    from src.data_utils import load_dataset
    non_existent = project_root / "data" / "non_existent_file_test.csv"
    with pytest.raises(FileNotFoundError):
        load_dataset(non_existent)


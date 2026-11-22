# Biomedical Data Reduction Interactive Dashboard

An interactive, scientifically accurate research demonstration dashboard for our BTech academic research project:

**Project Title:** Reducing High-Dimensional Biomedical Data for Early Disease Signals  
**Target Dataset:** `Brain GSE50161` (Affymetrix Gene Expression Microarray)  
**Authors / Academic Level:** BTech 3rd-Year Academic Project  
**Tech Stack:** Python 3.12, Streamlit, Plotly, Pandas, NumPy, Scikit-learn, SciPy  

---

## 1. Overview

This interactive dashboard synthesizes and visualizes all experimental results obtained across Phases 1 through 7 of our research project. It provides an intuitive, interactive interface designed for academic evaluation, project viva presentations, and experimental demonstrations.

The application allows users to:
1. Inspect the high-dimensional brain tissue dataset structure and phenotypic class distributions.
2. Interactively explore the Principal Component Analysis (PCA) variance spectrum and dynamic 2D/3D score projections.
3. Compare the three unsupervised component retention criteria from Phase 5 (95% Cumulative Variance, Scree Elbow, and Parallel Analysis).
4. Review leakage-free 5-fold cross-validation classification benchmarks and interactive confusion matrices.
5. Examine intrinsic dimensionality estimates across local geometric (TwoNN, Levina–Bickel MLE) and global spectral (Participation Ratio) estimators.
6. Understand the scientific boundaries, limitations, and methodological rigor of high-dimensional biomedical analysis.

---

## 2. Directory Structure

```
dashboard/
├── app.py                # Main Streamlit application with multi-page navigation
├── utils.py              # Helper functions, cached data loaders, and visual palettes
├── requirements.txt      # Dashboard-specific dependencies
└── README.md             # Launch instructions and feature overview
```

---

## 3. How to Run the Dashboard

### Prerequisites
Ensure your Python environment has the required dependencies installed:

```bash
pip install -r dashboard/requirements.txt
```

### Launch Command
From the project root directory (`c:\LPU\SEM5\Unsupervised\Project`), execute:

```bash
streamlit run dashboard/app.py
```

Or from within the `dashboard/` directory:

```bash
cd dashboard
streamlit run app.py
```

Once launched, Streamlit will open the application in your default web browser at `http://localhost:8501`.

---

## 4. Dashboard Features by Page

### 📌 1. Project Overview
- High-level project motivation, dataset dimensions, and top-level metrics.
- Summary of core findings: the PCA 95% variance model matched the all-features baseline's out-of-fold predictions (126/130 correct) while eliminating over 99.8% of input features.
- Explicit academic scope and clinical disclaimer: post-surgical tissue biopsy benchmark, not an early-disease clinical diagnostic tool.

### 📊 2. Data Exploration
- Structural profile: 130 samples across 5 neurological tissue classes, 54,675 probe sets ($P/N \approx 420.6 : 1$).
- Interactive class distribution bar chart color-coded by tissue class.
- Analysis of moderate class imbalance ($3.54 : 1$ ratio between ependymoma and normal controls).
- Transformed/normalized hybridization intensity distribution parameters (exact $\log_2$ scale unverified from raw metadata).
- Crucial biological clarification on Affymetrix probe sets vs. unique individual genes.

### 📉 3. PCA Analysis
- **Explained Variance Spectrum:** Interactive slider ($k \in [1, 129]$) dynamically reporting individual variance, cumulative variance, and dimensions eliminated, with data-derived milestone indicators (50% at PC5, 70% at PC16, 80% at PC31, 90% at PC60, 95% at PC85).
- **Interactive 2D & 3D Projections:** Selectable component axes (PC1–PC10) with optional 3D scatter mode, tooltips, and cluster separation visualization.
- **In-Sample Reconstruction Error:** Plotly line chart displaying full-dataset, in-sample exploratory reconstruction MSE from Phase 4 dropping from $0.3495$ at $k=2$ down to $0.0000$ at $k=129$ (distinguished from held-out validation error from Phase 6).

### 🎯 4. Component Selection
- Comparative analysis of the three unsupervised retention criteria:
  - 95% Cumulative Variance ($k=85$ full, $k \approx 69.4$ CV mean)
  - Scree Plot / Elbow Method ($k=14$ full, $k \approx 13.6$ CV mean)
  - Horn's Parallel Analysis ($k=17$ full, $k \approx 14.4$ CV mean)
- Interactive Plotly chart showing scree chord geometry, Monte Carlo randomized 95th-percentile curve, and variance cutoffs.
- Scientific discussion on why heuristic signal boundaries differ from conservative variance preservation thresholds.

### 🏆 5. Classification Results
- 5-fold cross-validation performance comparison across Balanced Accuracy, Macro F1-Score, and Overall Accuracy with fold sample standard deviation error bars ($ddof=1$).
- Interactive out-of-fold confusion matrix heatmap for each model with sample-level misclassification drill-down.
- Convergence sensitivity analysis expander (`max_iter=2000`) confirming full convergence and 0 prediction changes across all 130 samples.

### 📐 6. Intrinsic Dimensionality
- Primary estimates: Participation Ratio ($14.54$), TwoNN ($10.91$ full on 129 points, $11.73$ 90% trimmed on 116 points), Levina–Bickel MLE ($11.72$ local arithmetic mean vs. $8.11$ pooled harmonic mean at $k=10$).
- Sensitivity diagnostics: Levina–Bickel MLE across $k \in \{5, 8, 10, 15, 20\}$ and explicit TwoNN point accounting ($N=129$ valid points, $N=116$ trimmed).
- Mathematical explanation for the AM–HM inequality discrepancy between local mean and pooled MLE.
- Synthesis chart comparing intrinsic dimensionality with PCA retention benchmarks, explaining broad compatibility without claiming mathematical proof of an exact biological constant.

### 📋 7. Conclusions & Limitations
- Core research conclusions: $>99.8\%$ dimensionality reduction, compact manifold vs. fine boundary separation, independent geometric validation.
- Critical methodological limitations: extreme $P \gg N$ ratio, sample-bounded matrix rank (129), discrete tumor clustering, lack of pre-symptomatic or longitudinal labels.
- Deliverables index and future academic research directions.

---

## 5. Automated Testing and Verification

To verify that the dashboard application and its underlying data dependencies execute cleanly without runtime exceptions, an automated test suite can be executed:

```bash
python dashboard/test_app.py
```

This automated test validates:
1. Complete schema and data integrity across all 9 experimental CSV results files.
2. In-memory data loading and caching (`load_dataset_cached`, `compute_pca_scores_cached`).
3. Streamlit application compilation and imports without syntax warnings.
4. Correct derivation of variance milestones and error bar conventions.

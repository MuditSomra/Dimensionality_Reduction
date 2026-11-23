# Biomedical PCA Lab
### Interactive Dimensionality Reduction & Research Explorer

An interactive, scientifically rigorous research application designed for academic evaluation, research demonstration, and in-depth exploration of high-dimensional biomedical dimensionality reduction:

- **Project Title:** Reducing High-Dimensional Biomedical Data for Early Disease Signals
- **Application Name:** **Biomedical PCA Lab**
- **Subtitle:** *Interactive Dimensionality Reduction & Research Explorer*
- **Target Dataset:** `Brain GSE50161` (Affymetrix Gene Expression Microarray)
- **Cohort Profile:** 130 tissue samples across 5 categories, 54,675 probe sets ($P/N \approx 420.6 : 1$)
- **Academic Level:** BTech 3rd-Year Academic Research Project (Phases 1–7)
- **Tech Stack:** Python 3.12, Streamlit, Plotly, Pandas, NumPy, Scikit-learn, Pytest

---

## 1. Application Overview & Dual Purpose

The **Biomedical PCA Lab** serves two distinct purposes in one cohesive application:

1. **🔬 Research Lab:** Enables interactive exploration where users manipulate PCA component counts ($k$), inspect data distributions, view dynamic 2D and 3D projections, evaluate reconstruction errors, and compare cross-validated classification models.
2. **📖 Research Explained:** Provides comprehensive, educational explanations of the research problem, machine learning methodology, experimental discoveries, graph reading guides, and scientific limitations at both beginner and technical levels.

---

## 2. Navigation Structure

The application features a modern light theme (`#F8FAFC` background, `#FFFFFF` cards, `#2563EB` primary blue, `#0D9488` teal, `#0F172A` text) and a clean sidebar with exactly **two top-level navigation groups**:

### Group 1: 🔬 Research Lab
1. **Dataset Explorer:** Inspect cohort composition, feature dimensions ($N=130, P=54,675$), class distribution, probe set vs. gene distinctions, and raw feature matrix preview.
2. **PCA Playground:** Interactive component tuning slider ($k \in [1, 129]$), quick selection buttons (Elbow $k=14$, Parallel Analysis $k=17$, 95% Variance $k=85$), dual variance spectrum scree plot, 2D/3D projections, measured in-sample reconstruction MSE, and side-by-side configuration comparison.
3. **Classification Results:** Benchmark comparing the All-Features Baseline against the three PCA models across 5-fold cross-validation with fold standard deviation error bars, out-of-fold confusion matrix with normalized recall option, and advanced diagnostics expanders.

### Group 2: 📖 Research Explained
1. **Research Problem:** Explains biomedical expression data, the $P \gg N$ curse of dimensionality, geometric sparsity, why dimensionality reduction is essential, project research objectives, and why PCA was selected.
2. **Dataset & Methodology:** Detailed 8-stage research pipeline, centering without feature standardization, stratified 5-fold cross-validation, leak-free training-fold PCA projection fitting, and evaluation metric formulations.
3. **Understanding Graphs:** An educational graph gallery featuring all 8 experimental figures, equipped with a **Simple (Intuitive) / Technical (Methodological)** explanation toggle, covering axes, values, scientific takeaways, and mathematical notes.
4. **Experiments & Discoveries:** Stage-by-stage walkthrough of findings from Phases 3–7 (baseline benchmark, variance concentration, component selection criteria, classification parity, and intrinsic dimensionality geometry).
5. **Conclusions & Limitations:** Summary of key empirical discoveries, transparent academic limitations (small cohort, single platform, post-surgical specimens, linear scope), and final project conclusions.

---

## 3. Directory Structure

```
dashboard/
├── app.py                # Main Streamlit application with grouped navigation
├── components.py         # UI cards, contextual 'Why?' callouts, graph explanation guides, & CSS
├── utils.py              # Cached data loaders, color palettes, and session state manager
├── test_app.py           # Automated testing suite using Streamlit AppTest & Pytest
├── requirements.txt      # Dashboard dependencies
└── README.md             # Launch instructions, feature documentation, & methodology guide
```

---

## 4. How to Launch & Run Tests

### Prerequisites
Install all dashboard requirements from the repository root:
```bash
pip install -r dashboard/requirements.txt
```

### Run the Application
From the project root (`c:\LPU\SEM5\Unsupervised\Project`):
```bash
streamlit run dashboard/app.py
```
Open your browser at `http://localhost:8501`.

### Run Automated Testing Suite
Execute the pytest suite covering all 8 navigation pages, interactive sliders, quick buttons, toggles, scientific numerical consistency, and missing-file handling:
```bash
pytest dashboard/test_app.py -v
```

---

## 5. Verified Experimental Results Reference

All figures and values displayed in the dashboard are derived directly from the authoritative result files in `results/`:

| Model / Method | Retained Dims (Full Data) | Retained Dims (CV Mean) | Mean Balanced Acc | Mean Overall Acc | Mean Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **All-Features Baseline** | 54,675 | 54,675 | **96.65% ± 4.36%** | 96.92% ± 4.21% | 96.56% ± 4.71% |
| **PCA 95% Cumulative Variance** | 85 | 69.4 | **96.65% ± 4.36%** | 96.92% ± 4.21% | 96.56% ± 4.71% |
| **PCA Scree Elbow** | 14 | 13.6 | **92.57% ± 7.60%** | 93.08% ± 6.94% | 92.22% ± 8.53% |
| **PCA Parallel Analysis** | 17 | 14.4 | **91.81% ± 7.06%** | 93.08% ± 6.94% | 91.90% ± 7.94% |

### Core Finding
The **95% Variance PCA model** matched the baseline's out-of-fold predictions identically in the evaluated 5-fold cross-validation experiment (**126 / 130 correct**, 96.65% balanced accuracy), while reducing input features by over **99.8%** (from 54,675 features to a mean of 69.4 components per training fold).

### In-Sample Reconstruction Error (Phase 4)
Reconstruction MSE reflects full-dataset in-sample exploratory reconstruction (dropping from 0.349 at $k=2$ to 0.000 at $k=129$), and was evaluated strictly at $k \in \{2, 5, 10, 20, 30, 50, 75, 100, 129\}$. At all other component counts, the application displays *"Not evaluated at this exact component count"*.

### Intrinsic Dimensionality Estimates (Phase 7)
- **Participation Ratio (PR):** 14.54
- **TwoNN Estimator:** 10.91 (full dataset) | 11.73 (10% trimmed)
- **Levina-Bickel MLE (k=10):** 11.72 (Local arithmetic mean) vs. 8.11 (Pooled harmonic mean)

---

## 6. Scientific Limitations & Boundaries

To preserve scientific rigor, the application explicitly highlights key methodological boundaries:
1. **Small Sample Size ($N=130$):** While typical for specialized neurological biopsy studies, 130 samples limits statistical power.
2. **Single-Dataset Cohort:** Evaluated solely on `GSE50161`; requires external multi-center clinical validation cohorts before clinical consideration.
3. **Post-Surgical Diagnostic Specimens:** Samples originate from confirmed post-surgical biopsy resections, not early asymptomatic screening assays.
4. **Linear Model Scope:** Evaluates linear PCA and logistic regression; non-linear manifold topologies were not explored.
5. **No Causal Biomarkers:** PCA components are dense linear combinations of all 54,675 probes; individual gene biomarkers cannot be directly deduced from principal axes alone.
6. **Unverified Normalization Scale:** Probe expression measurements represent transformed/normalized hybridization intensities with unverified $\log_2$ scaling.

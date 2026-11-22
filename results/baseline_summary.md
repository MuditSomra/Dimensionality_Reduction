# All-Features Baseline Classification Summary

**Project Title:** Reducing High-Dimensional Biomedical Data for Early Disease Signals  
**Academic Level:** BTech 3rd-Year Academic Project  
**Associated Notebook:** `notebooks/03_baseline_model.ipynb`  
**Metrics File:** `results/baseline_metrics.csv`  
**Dataset:** `Brain_GSE50161.csv`  

---

## 1. Dataset Dimensions and Setup

The all-features baseline classification experiment evaluates linear classification performance across all original Affymetrix microarray gene-expression probe sets:

| Dimension / Property | Value | Notes |
| :--- | :---: | :--- |
| **Total Samples ($N$)** | $130$ | Human brain tissue specimens |
| **Total Features ($P$)** | $54,675$ | Continuous Affymetrix probe sets (all features included) |
| **Feature-to-Sample Ratio ($P / N$)** | $420.57 : 1$ | High-dimensional biomedical regime |
| **Number of Classes** | $5$ | 4 tumor histologies + 1 normal control |
| **Dimensionality Reduction** | None | Establishes the full-dimensional reference benchmark |

---

## 2. Model and Cross-Validation Configuration

### Classifier:
- **Algorithm:** Regularized Logistic Regression (`sklearn.linear_model.LogisticRegression`)
- **Regularization:** L2 penalty (Ridge shrinkage)
- **Inverse Regularization Strength:** $C = 1.0$ (fixed starting value; no hyperparameter tuning on validation sets)
- **Solver:** `lbfgs` (multiclass cross-entropy optimization)
- **Maximum Iterations:** $500$ (full numerical convergence observed; zero warnings)

### Cross-Validation:
- **Scheme:** 5-Fold Stratified Cross-Validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`)
- **Splits:** 80% Training ($104$ samples) and 20% Validation ($26$ samples) per fold.
- **Fairness:** Identical fold partitions used for both baseline configurations.
- **Leakage Prevention:** All scalers and classifiers were fitted strictly on training folds via scikit-learn `Pipeline` objects.

---

## 3. Evaluated Baseline Configurations

1. **Baseline A — Original Feature Scale:**
   - Original transformed expression values used directly.
   - Pipeline: `[LogisticRegression(penalty='l2', C=1.0)]`
2. **Baseline B — Standardized Features:**
   - Features standardized strictly within each training fold.
   - Pipeline: `[StandardScaler() -> LogisticRegression(penalty='l2', C=1.0)]`

---

## 4. Cross-Validation Results

Both baseline models were evaluated across all 5 stratified folds:

| Model Configuration | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean $\pm$ Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline A: Balanced Accuracy** | $1.0000$ | $1.0000$ | $1.0000$ | $0.9214$ | $0.9111$ | **$0.9665 \pm 0.0460$** |
| **Baseline A: Macro F1-Score** | $1.0000$ | $1.0000$ | $1.0000$ | $0.9169$ | $0.9111$ | **$0.9656 \pm 0.0471$** |
| **Baseline B: Balanced Accuracy** | $1.0000$ | $1.0000$ | $1.0000$ | $0.9214$ | $0.9111$ | **$0.9665 \pm 0.0460$** |
| **Baseline B: Macro F1-Score** | $1.0000$ | $1.0000$ | $1.0000$ | $0.9169$ | $0.9111$ | **$0.9656 \pm 0.0471$** |

*Note:* Summary metrics report sample standard deviation ($ddof=1$) matching the notebook calculation. Full per-fold metrics are saved in `results/baseline_metrics.csv`.

---

## 5. Confusion Matrix Analysis (Out-of-Fold Predictions)

Because each sample received exactly one out-of-fold prediction, we aggregated the predictions across all 130 samples into a 5x5 confusion matrix:

| True Class \ Predicted Class | `ependymoma` | `glioblastoma` | `medulloblastoma` | `normal` | `pilocytic_astrocytoma` | Total Samples | Class Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ependymoma`** | **45** | 0 | 0 | 0 | 1 | 46 | $97.8\%$ |
| **`glioblastoma`** | 0 | **33** | 0 | 1 | 0 | 34 | $97.1\%$ |
| **`medulloblastoma`** | 1 | 0 | **21** | 0 | 0 | 22 | $95.5\%$ |
| **`normal`** | 0 | 0 | 0 | **13** | 0 | 13 | **$100.0\%$** |
| **`pilocytic_astrocytoma`** | 1 | 0 | 0 | 0 | **14** | 15 | $93.3\%$ |
| **Total** | 47 | 33 | 21 | 14 | 15 | **130** | **$96.9\%$ Overall** |

### Key Observations:
- **High Separability:** 126 out of 130 samples were classified correctly out-of-fold ($96.92\%$ overall raw accuracy).
- **Normal Tissue Control:** All 13 normal control samples were correctly identified ($100\%$ sensitivity). Only one glioblastoma tumor was misclassified as normal.
- **Tumor Misclassifications:** Only 3 tumor samples were confused with another tumor subtype (1 ependymoma with pilocytic astrocytoma, 1 pilocytic astrocytoma with ependymoma, and 1 medulloblastoma with ependymoma). Both ependymoma and pilocytic astrocytoma share glial/astrocytic lineages.

---

## 6. Comparison of Scaling Approaches

- **Prediction Identity:** In this experiment, Baseline A (original feature scale) and Baseline B (fold-standardized features) produced **identical out-of-fold predictions** for all 130 samples across all 5 folds.
- **Empirical Context:** The dataset consists of normalized expression measurements that share a common continuous scale. In this specific run, L2 regularization with $C = 1.0$ produced the exact same discrete predictions whether features were used on their original scale or standardized within each fold. We observe this as an empirical outcome of our experiment, noting that identical predictions on held-out folds do not prove that underlying decision boundaries or feature weightings are strictly identical.
- **Runtime Observation:** In our recorded cross-validation execution, fitting the standardized pipeline completed in approximately half the runtime (~38 seconds vs. ~78 seconds for the unscaled pipeline). We report this as an empirical observation from our specific run, rather than a universal property.

---

## 7. Limitations and Academic Framing

1. **Cohort Size ($N = 130$):** High performance on 130 samples must be viewed with appropriate caution. The 4 misclassifications represent only $\approx 3\%$ of the cohort.
2. **Benchmark Role:** This model proves that the raw 54,675-dimensional space contains strong linearly separable signal. It serves as our **reference benchmark** for subsequent PCA experiments.
3. **No Unwarranted Clinical Claims:** These results demonstrate mathematical separability on benchmark microarray data and do not imply clinical diagnostic readiness or early disease detection in patients.
4. **No Assumption About PCA:** We do not assume that PCA will increase accuracy; rather, the objective of PCA will be to test whether a compact representation (e.g. 10 to 50 components) can match this $\approx 96.65\%$ benchmark while discarding over 99.9% of the dimensions.

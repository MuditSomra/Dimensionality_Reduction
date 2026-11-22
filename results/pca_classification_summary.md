# PCA-Based Classification and Model Evaluation Summary Report

**Project Title:** Reducing High-Dimensional Biomedical Data for Early Disease Signals  
**Stage:** Supervised Model Evaluation on PCA-Reduced Representations  
**Dataset:** `Brain_GSE50161.csv` (130 samples, 54,675 gene-expression probe sets, 5 tissue classes)  
**Output Files:**
- Notebook: [`notebooks/06_model_evaluation.ipynb`](file:///c:/LPU/SEM5/Unsupervised/Project/notebooks/06_model_evaluation.ipynb)
- Per-Fold Metrics (Primary Protocol): [`results/pca_classification_metrics.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/pca_classification_metrics.csv)
- Out-of-Fold Predictions (Primary Protocol): [`results/pca_classification_predictions.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/pca_classification_predictions.csv)
- Diagnostic Sensitivity Metrics: [`results/pca_convergence_sensitivity.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/pca_convergence_sensitivity.csv)
- Diagnostic Sensitivity Predictions: [`results/pca_convergence_sensitivity_predictions.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/pca_convergence_sensitivity_predictions.csv)
- Figures:
  - Performance Comparison: [`results/figures/pca_classification_comparison.png`](file:///c:/LPU/SEM5/Unsupervised/Project/results/figures/pca_classification_comparison.png)
  - Confusion Matrices: [`results/figures/pca_classification_confusion_matrices.png`](file:///c:/LPU/SEM5/Unsupervised/Project/results/figures/pca_classification_confusion_matrices.png)
  - Cross-Validation Component Counts: [`results/figures/pca_component_counts_cv.png`](file:///c:/LPU/SEM5/Unsupervised/Project/results/figures/pca_component_counts_cv.png)

---

## 1. Executive Summary and Main Findings

The primary objective of this experiment was to investigate whether unsupervised Principal Component Analysis (PCA) can compress high-dimensional gene-expression data ($P = 54,675$) into a drastically smaller representation without sacrificing downstream classification accuracy.

Using a strictly leakage-free 5-fold cross-validation scheme, we evaluated the three component-retention criteria from our component selection stage against the all-features logistic-regression baseline:

1. **PCA with 95% Cumulative Variance Retention ($k \approx 69.4$ components):**  
   Achieved **identical classification performance** to the all-features baseline ($0.9665 \pm 0.0460$ balanced accuracy, $0.9656 \pm 0.0471$ macro F1, $0.9692 \pm 0.0421$ overall accuracy, 126/130 correct out-of-fold predictions) while removing **54,605.6 features (99.87% dimensionality reduction)**.
2. **PCA Scree Elbow ($k \approx 13.6$ components):**  
   Achieved **$0.9257 \pm 0.0894$ balanced accuracy**, **$0.9222 \pm 0.0853$ macro F1**, and **$0.9308 \pm 0.0632$ overall accuracy** (121/130 correct predictions) with a **99.98% dimensionality reduction** down to ~14 components (a modest 4.08 percentage-point drop in balanced accuracy).
3. **PCA Parallel Analysis ($k \approx 14.4$ components):**  
   Achieved **$0.9181 \pm 0.0830$ balanced accuracy**, **$0.9190 \pm 0.0794$ macro F1**, and **$0.9308 \pm 0.0570$ overall accuracy** (121/130 correct predictions) with a **99.97% dimensionality reduction** (a 4.84 percentage-point drop in balanced accuracy).

---

## 2. Dataset and Evaluation Protocol

- **Sample Size ($N$):** 130 human brain tissue samples.
- **Feature Space ($P$):** 54,675 original expression probe features.
- **Classes ($K = 5$):** `ependymoma` ($n=46$), `glioblastoma` ($n=34$), `medulloblastoma` ($n=22$), `pilocytic_astrocytoma` ($n=15$), and `normal` control brain tissue ($n=13$).
- **Cross-Validation Scheme:** Exactly `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, identical to the all-features baseline stage. Each fold contains approximately 104 training samples and 26 validation samples.
- **Classifier:** L2-regularized Logistic Regression with $C=1.0$, `solver="lbfgs"`, `max_iter=500`, and `random_state=42`.
- **Feature Scaling:** Consistent with earlier stages, PCA was applied to the original transformed/normalized expression measurements with internal mean-centering and no `StandardScaler`. The classifier received unscaled PCA component scores.
- **Solver Warning & Convergence Policy:** `ConvergenceWarning` was not globally suppressed. Solver iterations and convergence status were recorded and analyzed across all fits without modifying the established hyperparameter specifications.

---

## 3. Strict Data Leakage Prevention

In high-dimensional biology, data leakage during dimensionality reduction produces overly optimistic and invalid performance estimates. We enforced a strict leakage-free protocol across all five cross-validation folds:

1. **Training Isolation:** The dataset was split into training and validation sets before any PCA processing.
2. **Training-Fold Only PCA Fitting:** PCA (`svd_solver="full"`, `random_state=42`) was fitted exclusively on the 104 training samples of each fold. Neither the feature means nor the loading vectors had access to validation data.
3. **Training-Fold Component Selection:**
   - **95% Variance:** $k$ was selected as the smallest index reaching $\ge 95\%$ cumulative variance on the training-fold spectrum.
   - **Scree Elbow:** Computed via the normalized maximum-distance-to-chord method applied exclusively to the training-fold variance spectrum (maximum rank $\le 103$).
   - **Parallel Analysis:** 100 independent column-wise randomizations were executed on the training fold only (using seed `42 + fold_idx`), extracting the 95th-percentile threshold from the $104 \times 104$ training Gram matrix.
4. **Validation Transformation:** Validation samples were projected into the PCA subspace using the training-learned projection matrix $\mathbf{W}_{\text{train}}$ and training mean vector $\boldsymbol{\mu}_{\text{train}}$:
   $$\mathbf{Z}_{\text{val}} = (\mathbf{X}_{\text{val}} - \boldsymbol{\mu}_{\text{train}}) \mathbf{W}_{\text{train}}$$
5. **No Full-Dataset Leakage:** Full-dataset PCA results from earlier exploratory stages ($k=14, 17, 85$) were treated as descriptive reference benchmarks, never as fixed parameters in the cross-validation loop.

---

## 4. All-Features Baseline Reference

From [`results/baseline_metrics.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/baseline_metrics.csv), regularized Logistic Regression on all 54,675 features under the identical 5-fold cross-validation split achieved:
- **Baseline A (Original Scale, Primary Benchmark):**
  - Mean Balanced Accuracy: **0.9665** (sample SD: **0.0460**, `ddof=1`)
  - Mean Macro F1-Score: **0.9656** (sample SD: **0.0471**, `ddof=1`)
  - Mean Overall Accuracy: **0.9692** (sample SD: **0.0421**, `ddof=1`)
  - Fold scores:
    - Fold 1: Balanced Acc = $1.0000$, Macro F1 = $1.0000$, Overall Acc = $1.0000$ (26/26 correct)
    - Fold 2: Balanced Acc = $1.0000$, Macro F1 = $1.0000$, Overall Acc = $1.0000$ (26/26 correct)
    - Fold 3: Balanced Acc = $1.0000$, Macro F1 = $1.0000$, Overall Acc = $1.0000$ (26/26 correct)
    - Fold 4: Balanced Acc = $0.9214$, Macro F1 = $0.9169$, Overall Acc = $0.9231$ (24/26 correct)
    - Fold 5: Balanced Acc = $0.9111$, Macro F1 = $0.9111$, Overall Acc = $0.9231$ (24/26 correct)
  - Out-of-fold correct predictions: 126 / 130 samples.

---

## 5. Performance Summary Across Evaluated Configurations

All values represent mean and sample standard deviation (`ddof=1`) across the 5 stratified folds:

| Model Configuration | Mean Retained Components ($k$) | Dimensionality Reduction (%) | Balanced Accuracy (Mean $\pm$ SD) | Macro F1-Score (Mean $\pm$ SD) | Overall Accuracy (Mean $\pm$ SD) | Held-Out Reconstruction MSE | Diff vs. Baseline (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All-Features Baseline** | 54,675.0 | 0.0% | **0.9665 $\pm$ 0.0460** | **0.9656 $\pm$ 0.0471** | **0.9692 $\pm$ 0.0421** | N/A | Reference |
| **PCA 95% Variance** | 69.4 | **99.87%** | **0.9665 $\pm$ 0.0460** | **0.9656 $\pm$ 0.0471** | **0.9692 $\pm$ 0.0421** | **0.168732 $\pm$ 0.009030** | **0.00 pp** |
| **PCA Scree Elbow** | 13.6 | **99.98%** | **0.9257 $\pm$ 0.0894** | **0.9222 $\pm$ 0.0853** | **0.9308 $\pm$ 0.0632** | **0.214269 $\pm$ 0.016926** | **-4.08 pp** |
| **PCA Parallel Analysis** | 14.4 | **99.97%** | **0.9181 $\pm$ 0.0830** | **0.9190 $\pm$ 0.0794** | **0.9308 $\pm$ 0.0570** | **0.210864 $\pm$ 0.013101** | **-4.84 pp** |

*Note: Differences from baseline are reported in percentage points (pp) on balanced accuracy.*

---

## 6. Fold-Wise Selected Component Counts

Because component selection was performed independently within each training fold ($N_{\text{train}} = 104$, rank $\le 103$), the selected component counts varied naturally:

| Fold Index | Training Samples | Validation Samples | PCA 95% Variance ($k$) | PCA Scree Elbow ($k$) | PCA Parallel Analysis ($k$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 104 | 26 | 69 | 14 | 14 |
| **Fold 2** | 104 | 26 | 69 | 14 | 14 |
| **Fold 3** | 104 | 26 | 69 | 12 | 14 |
| **Fold 4** | 104 | 26 | 70 | 14 | 15 |
| **Fold 5** | 104 | 26 | 70 | 14 | 15 |
| **Mean $\pm$ SD** | 104.0 | 26.0 | **69.4 $\pm$ 0.5** | **13.6 $\pm$ 0.9** | **14.4 $\pm$ 0.5** |

### Stability Observations:
- **95% Variance:** Highly stable, selecting 69 components in 3 folds and 70 in 2 folds.
- **Scree Elbow:** Selected 14 components in 4 folds and 12 in 1 fold.
- **Parallel Analysis:** Selected 14 components in 3 folds and 15 in 2 folds.
- **Full-Dataset vs. Fold-Specific Selections:** On the full dataset ($N = 130$, rank 129), earlier exploratory analysis selected $k=85$ for 95% variance and $k=17$ for parallel analysis. Within training folds ($N = 104$, rank 103), the smaller sample size naturally concentrates variance into fewer total components, resulting in $k \approx 69.4$ for 95% variance and $k \approx 14.4$ for parallel analysis.

---

## 7. Primary Solver Convergence Diagnostics (`max_iter=500`)

To ensure complete scientific transparency, `ConvergenceWarning` was monitored and recorded without global suppression under the primary protocol ($C=1.0$, `solver="lbfgs"`, `max_iter=500`, `random_state=42`):

| Method | Fold | $k$ | Iterations Reached | Converged | Status Note |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **PCA 95% Variance** | 1 | 69 | 306 | Yes | Converged within iteration limit |
| **PCA 95% Variance** | 2 | 69 | 377 | Yes | Converged within iteration limit |
| **PCA 95% Variance** | 3 | 69 | 352 | Yes | Converged within iteration limit |
| **PCA 95% Variance** | 4 | 70 | 206 | Yes | Converged within iteration limit |
| **PCA 95% Variance** | 5 | 70 | 148 | Yes | Converged within iteration limit |
| **PCA Scree Elbow** | 1 | 14 | 500 | No | Reached `max_iter=500` |
| **PCA Scree Elbow** | 2 | 14 | 500 | No | Reached `max_iter=500` |
| **PCA Scree Elbow** | 3 | 12 | 500 | No | Reached `max_iter=500` |
| **PCA Scree Elbow** | 4 | 14 | 500 | No | Reached `max_iter=500` |
| **PCA Scree Elbow** | 5 | 14 | 500 | No | Reached `max_iter=500` |
| **PCA Parallel Analysis** | 1 | 14 | 500 | No | Reached `max_iter=500` |
| **PCA Parallel Analysis** | 2 | 14 | 500 | No | Reached `max_iter=500` |
| **PCA Parallel Analysis** | 3 | 14 | 500 | No | Reached `max_iter=500` |
| **PCA Parallel Analysis** | 4 | 15 | 318 | Yes | Converged within iteration limit |
| **PCA Parallel Analysis** | 5 | 15 | 500 | No | Reached `max_iter=500` |

### Key Convergence Findings:
1. **Full Convergence in 95% Variance Model:** All 5 folds of the 95% variance model converged cleanly within 148 to 377 iterations.
2. **Behavior of Low-Dimensional Models:** For compact models ($k \approx 12-15$), the L-BFGS optimizer reached the maximum budget of 500 iterations in most folds.
3. **Investigation:** When training on unscaled PCA scores, the variance across components spans several orders of magnitude ($\lambda_1 \approx 4800$ vs $\lambda_{14} \approx 650$). In a lower-dimensional subspace, this eigenvalue spread creates ill-conditioned Hessian curvature that requires more iterations to satisfy the strict gradient stopping tolerance (`tol=1e-4`), even though loss and classification boundaries have effectively stabilized. Conversely, expanding the subspace to 69–70 components provides additional gradient dimensions that facilitate convergence within 500 iterations.
4. **Methodological Integrity:** In accordance with the prompt requirements, the primary experiment's hyperparameters ($C=1.0$, `solver="lbfgs"`, `max_iter=500`, `random_state=42`) were preserved without modification.

---

## 8. Convergence Sensitivity Analysis (`max_iter=2000`)

To rigorously verify whether the `ConvergenceWarning` observed in the compact models at `max_iter=500` had any practical impact on decision boundaries or evaluation metrics, we conducted an independent convergence sensitivity check.

### Diagnostic Protocol:
- **Scope:** Evaluated exclusively on the Scree Elbow and Parallel Analysis models.
- **Preserved Conditions:** Reused the exact 5-fold cross-validation splits, training-fold PCA projection matrices, and fold-specific component selections ($k \in \{12, 14\}$ for Elbow; $k \in \{14, 15\}$ for Parallel Analysis).
- **Modification:** Increased the optimizer budget to `max_iter=2000` while keeping all other hyperparameters unchanged ($C=1.0$, `penalty="l2"`, `solver="lbfgs"`, `random_state=42`).
- **Data Isolation:** All sensitivity outputs were saved independently to [`results/pca_convergence_sensitivity.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/pca_convergence_sensitivity.csv) and [`results/pca_convergence_sensitivity_predictions.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/pca_convergence_sensitivity_predictions.csv), preserving the primary Phase 6 files intact.

### Sensitivity Results (`max_iter=2000`):

| Method | Fold | $k$ | Iterations Reached | Converged | Balanced Accuracy | Macro F1 | Overall Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PCA Scree Elbow** | 1 | 14 | **838** | **Yes** | 0.9800 | 0.9741 | 0.9615 |
| **PCA Scree Elbow** | 2 | 14 | **1,400** | **Yes** | 1.0000 | 1.0000 | 1.0000 |
| **PCA Scree Elbow** | 3 | 12 | **933** | **Yes** | 0.9778 | 0.9660 | 0.9615 |
| **PCA Scree Elbow** | 4 | 14 | **607** | **Yes** | 0.7881 | 0.7943 | 0.8462 |
| **PCA Scree Elbow** | 5 | 14 | **884** | **Yes** | 0.8825 | 0.8767 | 0.8846 |
| **PCA Parallel Analysis** | 1 | 14 | **838** | **Yes** | 0.9800 | 0.9741 | 0.9615 |
| **PCA Parallel Analysis** | 2 | 14 | **1,400** | **Yes** | 1.0000 | 1.0000 | 1.0000 |
| **PCA Parallel Analysis** | 3 | 14 | **1,732** | **Yes** | 0.9111 | 0.9156 | 0.9231 |
| **PCA Parallel Analysis** | 4 | 15 | **318** | **Yes** | 0.7881 | 0.7943 | 0.8462 |
| **PCA Parallel Analysis** | 5 | 15 | **574** | **Yes** | 0.9111 | 0.9111 | 0.9231 |

### Prediction Difference Analysis:
Comparing the out-of-fold predictions from the 2000-iteration sensitivity run against the primary 500-iteration predictions across all 130 samples:
- **PCA Scree Elbow:** **0 / 130 sample prediction changes (0.0% difference)**.
- **PCA Parallel Analysis:** **0 / 130 sample prediction changes (0.0% difference)**.

### Sensitivity Summary Statistics:
- **PCA Scree Elbow (`max_iter=2000`):**
  - Balanced Accuracy: **$0.9257 \pm 0.0894$** (identical to primary $0.9257 \pm 0.0894$)
  - Macro F1-Score: **$0.9222 \pm 0.0853$** (identical to primary $0.9222 \pm 0.0853$)
  - Overall Accuracy: **$0.9308 \pm 0.0632$** (identical to primary $0.9308 \pm 0.0632$)
- **PCA Parallel Analysis (`max_iter=2000`):**
  - Balanced Accuracy: **$0.9181 \pm 0.0830$** (identical to primary $0.9181 \pm 0.0830$)
  - Macro F1-Score: **$0.9190 \pm 0.0794$** (identical to primary $0.9190 \pm 0.0794$)
  - Overall Accuracy: **$0.9308 \pm 0.0570$** (identical to primary $0.9308 \pm 0.0570$)

### Sensitivity Conclusions:
1. **Complete Full Convergence:** When granted an extended iteration limit of 2000, **every single model fit converged completely** without any warnings (reaching stopping tolerance between 318 and 1732 iterations).
2. **Absolute Decision Stability:** Despite the additional optimization iterations, **not a single validation prediction changed** across the entire 130-sample cohort for either model.
3. **Validation of Primary Results:** This confirms that at `max_iter=500`, the logistic-regression classifiers had already fully settled into their optimal loss minima and stable decision boundaries; the warning at 500 iterations was purely an artifact of strict gradient tolerance under ill-conditioned unscaled PCA eigenvalues. The primary conclusions remain completely robust and stable.

---

## 9. Held-Out Validation Reconstruction Error

Reconstruction error was evaluated on held-out validation samples using the training-fold PCA projection matrix and mean vector ($\hat{\mathbf{X}}_{\text{val}} = \mathbf{Z}_{\text{val}, k} \mathbf{W}_{k}^T + \boldsymbol{\mu}_{\text{train}}$):

| Method | Mean Retained Components ($k$) | Mean Validation Reconstruction MSE | Sample SD (`ddof=1`) | Error Reduction vs. Elbow (%) |
| :--- | :---: | :---: | :---: | :---: |
| **PCA Scree Elbow** | 13.6 | 0.214269 | 0.016926 | Baseline |
| **PCA Parallel Analysis** | 14.4 | 0.210864 | 0.013101 | 1.59% |
| **PCA 95% Variance** | 69.4 | **0.168732** | **0.009030** | **21.25%** |

### Reconstruction Insights:
- Reconstruction MSE decreases monotonically as more components are retained.
- Retaining 69.4 components reduced held-out reconstruction error by 21.25% relative to retaining ~14 components ($0.214269 \rightarrow 0.168732$).
- In this dataset, this improved feature reconstruction translated directly into higher classification fidelity, preserving the decision boundaries separating overlapping tumor subtypes.

---

## 10. Out-of-Fold Error Analysis and Confusion Patterns

From [`results/pca_classification_predictions.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/pca_classification_predictions.csv):

### Class-Wise Summary:
- **Normal Control Brain Tissue ($n = 13$):** All 13 normal control samples were correctly identified by all three PCA methods ($100\%$ sensitivity).
- **Glioblastoma ($n = 34$):**
  - Baseline and 95% Variance: 33 out of 34 samples correctly classified (Sample 908 misclassified as `normal` in Fold 4).
  - Scree Elbow: 32 out of 34 samples correctly classified (Sample 908 -> `normal` in Fold 4; Sample 885 -> `pilocytic_astrocytoma` in Fold 5).
  - Parallel Analysis: 33 out of 34 samples correctly classified (Sample 908 -> `normal` in Fold 4).
- **Medulloblastoma ($n = 22$):**
  - All models: 21 out of 22 samples correctly classified (Sample 923 misclassified as `ependymoma` in Fold 4).
- **Ependymoma ($n = 46$):**
  - Baseline and 95% Variance: 45 out of 46 samples correctly classified (Sample 876 misclassified as `pilocytic_astrocytoma` in Fold 5).
  - Scree Elbow: 43 out of 46 samples correctly classified (Sample 876 -> `pilocytic_astrocytoma` in Fold 5; Sample 875 -> `glioblastoma` in Fold 1; Sample 847 -> `medulloblastoma` in Fold 3).
  - Parallel Analysis: 43 out of 46 samples correctly classified (Sample 876 -> `pilocytic_astrocytoma` in Fold 5; Sample 875 -> `glioblastoma` in Fold 1; Sample 847 -> `medulloblastoma` in Fold 3).
- **Pilocytic Astrocytoma ($n = 15$):**
  - Baseline and 95% Variance: 14 out of 15 samples correctly classified (Sample 960 misclassified as `ependymoma` in Fold 5).
  - Scree Elbow: 12 out of 15 samples correctly classified (Sample 960 -> `ependymoma` in Fold 5; Sample 953 -> `glioblastoma` in Fold 4; Sample 959 -> `ependymoma` in Fold 4).
  - Parallel Analysis: 11 out of 15 samples correctly classified (Sample 960 -> `ependymoma` in Fold 5; Sample 961 -> `ependymoma` in Fold 3; Sample 953 -> `glioblastoma` in Fold 4; Sample 959 -> `ependymoma` in Fold 4).

### Detailed Enumeration of Additional Errors:
The 4 baseline errors (occurring identically in Baseline A and PCA 95% Variance) are:
1. Sample 908 (Fold 4): `glioblastoma` $\rightarrow$ `normal`
2. Sample 923 (Fold 4): `medulloblastoma` $\rightarrow$ `ependymoma`
3. Sample 876 (Fold 5): `ependymoma` $\rightarrow$ `pilocytic_astrocytoma`
4. Sample 960 (Fold 5): `pilocytic_astrocytoma` $\rightarrow$ `ependymoma`

In the more compact representations (Scree Elbow and Parallel Analysis, retaining ~12–15 components), 5 additional errors occurred. Importantly, **these additional errors are not confined to ependymoma versus pilocytic astrocytoma, but span multiple tumor classes**:
- **Scree Elbow additional misclassifications (5 samples):**
  1. Sample 875 (Fold 1): `ependymoma` $\rightarrow$ `glioblastoma`
  2. Sample 847 (Fold 3): `ependymoma` $\rightarrow$ `medulloblastoma`
  3. Sample 953 (Fold 4): `pilocytic_astrocytoma` $\rightarrow$ `glioblastoma`
  4. Sample 959 (Fold 4): `pilocytic_astrocytoma` $\rightarrow$ `ependymoma`
  5. Sample 885 (Fold 5): `glioblastoma` $\rightarrow$ `pilocytic_astrocytoma`
- **Parallel Analysis additional misclassifications (5 samples):**
  1. Sample 875 (Fold 1): `ependymoma` $\rightarrow$ `glioblastoma`
  2. Sample 847 (Fold 3): `ependymoma` $\rightarrow$ `medulloblastoma`
  3. Sample 961 (Fold 3): `pilocytic_astrocytoma` $\rightarrow$ `ependymoma`
  4. Sample 953 (Fold 4): `pilocytic_astrocytoma` $\rightarrow$ `glioblastoma`
  5. Sample 959 (Fold 4): `pilocytic_astrocytoma` $\rightarrow$ `ependymoma`

Rather than proving that specific biological mechanisms reside within particular component ranks (such as PCs 15–70), these empirical results indicate that retaining additional principal components up to the 95% variance threshold provided higher-dimensional subspace representations that improved out-of-fold linear decision boundaries across several overlapping tumor classes.

---

## 11. Academic Scope and Scientific Limitations

1. **Dimensionality Reduction Success:** PCA successfully reduced 54,675 dimensions down to ~69 components without any degradation in classification performance, confirming that the vast majority of original microarray dimensions are redundant for linear tissue classification.
2. **Compactness vs. Fine Discrimination:** When extreme compression is needed, ~14 components achieve >91.8% balanced accuracy and >93% overall accuracy. However, fine discrimination across adjacent tumor classes benefits from retaining components up to the 95% variance threshold.
3. **Small Sample Cohort ($N = 130$):** While results are rigorously cross-validated, testing on larger independent cohorts is necessary before drawing clinical diagnostic conclusions.
4. **Histological vs. Early Disease Signals:** The classification task distinguishes five established histological categories, not asymptomatic or early-stage disease states.

---

## 12. Conclusion

This evaluation demonstrates that **PCA-based dimensionality reduction preserves complete linear classification performance while eliminating over 99.8% of input features**. The 95% variance criterion ($k \approx 69.4$ components) provides the optimal operational configuration, matching the 54,675-feature baseline while dramatically reducing computational overhead and model complexity.

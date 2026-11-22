# Principal Component Retention and Selection Summary Report

**Project Title:** Reducing High-Dimensional Biomedical Data for Early Disease Signals  
**Stage:** Unsupervised Dimensionality Reduction — Component Selection  
**Dataset:** `Brain_GSE50161.csv` (130 samples, 54,675 expression probe features, 5 tissue classes)  
**Output Files:**
- Notebook: [`notebooks/05_component_selection.ipynb`](file:///c:/LPU/SEM5/Unsupervised/Project/notebooks/05_component_selection.ipynb)
- Comparison Table: [`results/component_selection.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/component_selection.csv)
- Figures:
  - Component Selection Comparison: [`results/figures/component_selection_comparison.png`](file:///c:/LPU/SEM5/Unsupervised/Project/results/figures/component_selection_comparison.png)
  - Scree Elbow Selection: [`results/figures/pca_elbow_selection.png`](file:///c:/LPU/SEM5/Unsupervised/Project/results/figures/pca_elbow_selection.png)
  - Horn's Parallel Analysis: [`results/figures/pca_parallel_analysis.png`](file:///c:/LPU/SEM5/Unsupervised/Project/results/figures/pca_parallel_analysis.png)

---

## 1. Executive Summary and Objectives

In this stage of our research, we investigated the critical problem of **principal component retention**: determining how many principal components to retain when reducing the high-dimensional brain tissue dataset from 54,675 probe sets down to a compact representation.

Retaining too few components risks discarding vital biological and diagnostic signals, whereas retaining too many diminishes the benefits of dimensionality reduction and retains noisy trailing components. We evaluated and compared three established component-retention criteria:
1. **95% Cumulative Explained Variance** (variance preservation benchmark)
2. **Scree Plot / Elbow Method** (maximum-distance-to-chord geometric method)
3. **Horn's Parallel Analysis** (Monte Carlo permutation testing against randomized reference eigenvalues)

---

## 2. Dataset and PCA Configuration

The dataset and exploratory PCA configuration established in Phase 4 were maintained:
- **Sample Size ($N$):** 130 samples across 5 histological classes (`ependymoma`: 46, `glioblastoma`: 34, `medulloblastoma`: 22, `pilocytic_astrocytoma`: 15, `normal`: 13).
- **Feature Space ($P$):** 54,675 gene-expression probe features ($P \gg N$).
- **Measurement Scale:** Original transformed/normalized expression measurements without `StandardScaler`.
- **Mean-Centering:** Features were mean-centered ($\mathbf{x}_i - \boldsymbol{\mu}$).
- **Matrix Rank & Maximum Nonzero Components:** Because $N = 130$, the centered feature matrix has mathematical rank at most $\min(N - 1, P) = 129$.
- **Unsupervised Evaluation:** All three retention criteria operated strictly on unsupervised feature variances and covariances; class labels were never used during component selection.

---

## 3. Description of Retention Criteria and Results

### Criterion 1: 95% Cumulative Explained Variance
- **Description:** Selects the smallest integer $k$ such that the cumulative explained variance ratio meets or exceeds 0.95 ($95\%$).
- **Selected Components ($k$):** **85 components**
- **Cumulative Variance Retained:** **95.16%** (`0.951558`)
- **Dimensions Removed:** 54,590 features
- **Dimensionality Reduction:** **99.84%**
- **Methodological Role:** Serves as a conservative baseline ensuring minimal information loss, but results in a relatively high-dimensional representation ($k = 85$) that includes trailing components with low individual variance ($\lambda_{85} = 48.06$).

### Criterion 2: Scree Plot / Elbow Method (Maximum-Distance-to-Chord)
- **Description:** Identifies the point of maximum curvature along the explained variance ratio curve. To ensure complete mathematical reproducibility and eliminate subjective visual guessing, we implemented the **Maximum-Distance-to-Chord Method** across all 129 components:
  1. Component indices ($1 \dots 129$) and variance ratios are normalized to $[0, 1]$.
  2. A chord is drawn connecting the leading point $(0, 1)$ to the terminal point $(1, 0)$.
  3. The perpendicular distance from each normalized point to this chord is computed.
  4. The component with the maximum perpendicular distance ($0.5966$) is chosen as the deterministic elbow.
- **Selected Components ($k$):** **14 components**
- **Cumulative Variance Retained:** **68.62%** (`0.686191`)
- **Dimensions Removed:** 54,661 features
- **Dimensionality Reduction:** **99.97%**
- **Methodological Role:** Provides an aggressive, parsimonious compression targeting the point of diminishing marginal variance returns.

### Criterion 3: Horn's Parallel Analysis
- **Description:** Monte Carlo simulation comparing empirical eigenvalues against eigenvalues generated from randomized datasets where cross-feature correlations have been destroyed.
- **Computational Formulation:** Because $P = 54,675$, constructing a full $54,675 \times 54,675$ covariance matrix is computationally prohibitive. We computed the $130 \times 130$ sample-space Gram matrix:
  $$\mathbf{G} = \frac{1}{N - 1} \mathbf{X}_{\text{centered}} \mathbf{X}_{\text{centered}}^T$$
  The eigenvalues of $\mathbf{G}$ are mathematically identical to the nonzero eigenvalues of the feature covariance matrix (observed eigenvalues verified to match Phase 4 PCA eigenvalues to within $5 \times 10^{-5}$).
- **Randomization Details:**
  - Repetitions: **100 independent permutations**
  - Random Seed: `42`
  - Shuffling Scheme: Vectorized column-wise independent permutation (`rng.permuted(axis=0)`), preserving marginal probe distributions and variances while destroying cross-feature associations.
  - Threshold: **95th percentile** of simulated eigenvalues at each component rank.
- **Consecutive-Leading-Components Selection Rule:** Retains consecutive leading components where observed eigenvalue exceeds the randomized 95th percentile, stopping at the first failure.
  - PC1 through PC17 strictly exceed the 95th percentile (e.g., PC17: observed $245.18$ vs. random 95th percentile $237.89$).
  - PC18 fails the threshold (observed $216.75$ vs. random 95th percentile $237.38$).
- **Selected Components ($k$):** **17 components**
- **Cumulative Variance Retained:** **71.42%** (`0.714170`)
- **Dimensions Removed:** 54,658 features
- **Dimensionality Reduction:** **99.97%**
- **Methodological Role:** Compares observed eigenvalues against rank-specific 95th-percentile thresholds from randomized permutations where cross-feature associations are disrupted.

---

## 4. Comprehensive Comparison Table

The comparative metrics for all three criteria are compiled in [`results/component_selection.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/component_selection.csv):

| Method | Selected Components ($k$) | Cumulative Variance (%) | Dimensions Removed | Reduction (%) | Primary Rationale |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Scree Elbow** | **14** | 68.62% | 54,661 | 99.97% | Maximum curvature / diminishing marginal variance |
| **Parallel Analysis** | **17** | 71.42% | 54,658 | 99.97% | Eigenvalues exceed rank-specific randomized 95th-percentile thresholds |
| **95% Variance** | **85** | 95.16% | 54,590 | 99.84% | Conservative variance preservation threshold |

---

## 5. Comparative Interpretation and Discussion

### Why the Criteria Disagree:
The disagreement among the three criteria reflects their fundamentally different mathematical definitions of "importance":
1. **The Scree Elbow ($k = 14$)** focuses purely on marginal efficiency. It selects the transition point where the variance curve bends from steep decay into a gradual plateau. It captures 68.62% of variance with only 14 dimensions.
2. **Parallel Analysis ($k = 17$)** tests whether observed component eigenvalues exceed empirical thresholds generated after disrupting cross-feature relationships. Under this procedure, components 1 through 17 exceeded their rank-specific randomized 95th-percentile eigenvalue thresholds, whereas component 18 did not. This demonstrates that these leading 17 components capture variance beyond what would be expected from independent feature permutations, without proving biological mechanism or clinical utility.
3. **95% Cumulative Variance ($k = 85$)** focuses on total variance preservation. Because the variance spectrum exhibits an elongated tail, capturing the final 24% of variance (from 71.42% to 95.16%) requires retaining an additional 68 components.

### Compactness vs. Information Trade-off:
- The **compact representations** ($k = 14$ and $k = 17$) achieve an extraordinary $\approx 3,200\times$ reduction in input dimensions while retaining approximately $70\%$ of the global data variance.
- The **conservative representation** ($k = 85$) retains nearly all variance but preserves trailing components that may capture minor batch or technical effects.

---

## 6. Scientific Limitations and Academic Scope

1. **Unsupervised Exploratory Results:** All component selections were conducted on the full dataset without reference to tissue labels. They represent exploratory structural benchmarks, not cross-validated classification models.
2. **Variance vs. Discriminative Signal:** High variance does not guarantee disease-class separability. An unsupervised component could represent non-pathological tissue variation or laboratory artifacts, while a lower-variance component could carry diagnostic signals.
3. **No Clinical or Causal Claims:** Principal components are global linear combinations across 54,675 probe sets and cannot be interpreted as causal disease biomarkers or early diagnostic tests.
4. **Finite Sample Size ($N = 130$):** Eigenvalue estimates in $P \gg N$ regimes are subject to finite-sample sampling variability.

---

## 7. Connection to Downstream Cross-Validated Classification

The candidate dimensionalities ($k = 14, 17, 85$) provide direct benchmark targets for downstream supervised evaluation against the all-features baseline:

### Reference Baseline (from Baseline Modeling Stage):
- **Model:** L2-regularized Logistic Regression ($C = 1.0$, `lbfgs`) on all 54,675 features.
- **Balanced Accuracy:** $0.9665 \pm 0.0460$ (5-fold stratified CV)
- **Macro F1-Score:** $0.9656 \pm 0.0471$ (5-fold stratified CV)

### Protocol for Leakage-Free Classification:
In downstream classification experiments:
1. **Training-Fold Fitting:** PCA must be fitted strictly on training folds ($N_{\text{train}} \approx 104$ samples).
2. **Rank Constraint:** With 104 training samples, centered PCA has mathematical rank at most $104 - 1 = 103$. The selected candidates ($14, 17, 85$) are strictly within this feasible rank range.
3. **Strict Validation Isolation:** Validation samples must be transformed using the PCA basis and mean vector learned solely from training data, preventing data leakage.

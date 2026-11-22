# Principal Component Analysis (PCA) Summary Report

**Project Title:** Reducing High-Dimensional Biomedical Data for Early Disease Signals  
**Stage:** Unsupervised Dimensionality Reduction via PCA  
**Dataset:** `Brain_GSE50161.csv` (Gene Expression Omnibus GSE50161)  
**Output Files:**
- Notebook: [`notebooks/04_pca_analysis.ipynb`](file:///c:/LPU/SEM5/Unsupervised/Project/notebooks/04_pca_analysis.ipynb)
- Variance Table: [`results/pca_variance.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/pca_variance.csv)
- Reconstruction Table: [`results/pca_reconstruction.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/pca_reconstruction.csv)
- Figures:
  - Scree Plot: [`results/figures/pca_scree_plot.png`](file:///c:/LPU/SEM5/Unsupervised/Project/results/figures/pca_scree_plot.png)
  - Cumulative Variance: [`results/figures/pca_cumulative_variance.png`](file:///c:/LPU/SEM5/Unsupervised/Project/results/figures/pca_cumulative_variance.png)
  - 2D Scatter Plot: [`results/figures/pca_2d_scatter.png`](file:///c:/LPU/SEM5/Unsupervised/Project/results/figures/pca_2d_scatter.png)
  - Reconstruction Error: [`results/figures/pca_reconstruction_error.png`](file:///c:/LPU/SEM5/Unsupervised/Project/results/figures/pca_reconstruction_error.png)

---

## 1. Executive Summary and Computational Setup

In this stage of our research, we investigated the high-dimensional structure of the brain tissue microarray dataset using **Principal Component Analysis (PCA)**. 

The primary objective was to reduce the original feature space of 54,675 Affymetrix probe sets into an ordered set of orthogonal, mutually uncorrelated components, quantify the variance distribution across components, evaluate low-dimensional visual clustering, and measure in-sample reconstruction error across varying component counts.

### Key Dataset and Solver Parameters:
- **Sample Count ($N$):** 130 samples.
- **Feature Count ($P$):** 54,675 gene-expression probe sets ($P \gg N$).
- **Classes ($K$):** 5 histological categories (`ependymoma`: 46, `glioblastoma`: 34, `medulloblastoma`: 22, `pilocytic_astrocytoma`: 15, `normal`: 13).
- **Unsupervised Formulation:** Class labels were strictly excluded from the feature matrix $X$ and were never used during PCA fitting.
- **Centering & Scaling:** Scikit-learn's `PCA` applies mean-centering ($\mathbf{x}_i - \boldsymbol{\mu}$) internally. Consistent with the original-scale baseline (Baseline A), features were analyzed on their **original transformed/normalized expression measurements** without applying `StandardScaler`, thereby preserving the natural variance differences among probe sets.
- **SVD Solver & Matrix Rank:** Because $P = 54,675$, constructing a full $54,675 \times 54,675$ covariance matrix would require $\approx 23.9\text{ GB}$ of memory. Instead, scikit-learn computes Singular Value Decomposition (SVD) on the centered data matrix using `svd_solver="full"` with `random_state=42`. Because $N = 130$, the mathematical rank of the centered matrix is at most $\min(N - 1, P) = 129$. Exactly 129 orthogonal principal components were extracted, capturing 100% of the in-sample variance.

---

## 2. Variance Spectrum and Key Components

The total variance across all 54,675 probe sets is **27,767.7973**. The 129 principal components collectively account for **100.0000%** of this variance ($\sum_{j=1}^{129} \text{ratio}_j = 1.000000$).

### Top 10 Principal Components Summary (Directly from `results/pca_variance.csv`):

| Component | Explained Variance ($\lambda_j$) | Explained Variance Ratio (%) | Cumulative Variance Ratio (%) |
| :---: | :---: | :---: | :---: |
| **PC1** | 4,848.8847 | 17.46% | 17.46% |
| **PC2** | 3,664.7036 | 13.20% | 30.66% |
| PC3 | 2,598.9181 | 9.36% | 40.02% |
| PC4 | 2,129.2063 | 7.67% | 47.69% |
| PC5 | 957.2081 | 3.45% | 51.13% |
| PC6 | 791.8019 | 2.85% | 53.99% |
| PC7 | 733.0033 | 2.64% | 56.63% |
| PC8 | 601.2271 | 2.17% | 58.79% |
| PC9 | 584.1447 | 2.10% | 60.89% |
| **PC10** | 561.8117 | 2.02% | 62.92% |

### Variance Observations:
- **PC1 and PC2 Dominance:** The first principal component explains $17.46\%$ of total variance, and the second explains $13.20\%$. Together, the first two components capture **$30.66\%$** of the global transcriptional variation across 54,675 dimensions.
- **Top 10 Concentration:** The first 10 principal components account for **$62.92\%$** of the total variance, demonstrating that a substantial majority of the variance is concentrated in a tiny fraction ($\approx 0.018\%$) of the original dimensionality.
- **Scree Plot Profile:** The scree plot shows a sharp drop over the first few components (from $17.46\%$ for PC1 to $3.45\%$ for PC5), after which the curve gradually levels into an elongated tail.
- **Observed Cumulative Milestones:** 
  - Cumulative variance crosses the $50\%$ milestone at component 5 ($51.13\%$).
  - Cumulative variance crosses the $95\%$ threshold at component 85 ($95.16\%$).
  - *Note:* The 95% threshold is an observed descriptive variance milestone. Formal component selection belongs to the next experiment.

---

## 3. Two-Dimensional PCA Visualization (PC1 vs. PC2)

The 130 samples were projected onto the two leading principal components (**PC1** and **PC2**), accounting for $30.66\%$ of cumulative variance.

### Cluster Observations by Tissue Category:
1. **Normal Brain Control Tissue ($n = 13$):**  
   The non-tumor normal samples form a distinct grouping in the upper-left quadrant of the projection, visibly separated from the four tumor classes along PC1 and PC2. This reflects substantial global variance differences between non-neoplastic control tissue and brain tumor samples in the measured feature space.
2. **Glioblastoma ($n = 34$):**  
   Glioblastoma samples occupy a distinct region primarily in the negative PC1, negative PC2 quadrant, forming a relatively cohesive grouping.
3. **Medulloblastoma ($n = 22$):**  
   Medulloblastoma samples group in the upper-right quadrant (high PC1, positive PC2).
4. **Ependymoma ($n = 46$) and Pilocytic Astrocytoma ($n = 15$):**  
   Ependymoma samples are distributed across the central and positive PC1 region. Pilocytic astrocytoma samples reside adjacent to and partially overlapping with the ependymoma cluster. Both represent neuroglial tumor categories, and their proximity in 2D illustrates geometric similarity in leading variance axes rather than proving shared developmental mechanisms or causal biological relationships.

> **Methodological Note:** Because PCA was fitted strictly without knowledge of tissue classes, the observed separation confirms that histological categories align with major directions of intrinsic variance. However, PCA components capture total variance across the dataset, which may include technical, laboratory, or batch factors alongside biological variation. Furthermore, 2D visual separation does not imply that 2 components are sufficient for optimal classification; subtle discriminatory signals between overlapping tumor subtypes may reside in higher-order components.

---

## 4. In-Sample Reconstruction Error Analysis

When projecting from 54,675 dimensions to $k$ components, an inverse transformation reconstructs an approximation of the original expression matrix:
$$\widehat{\mathbf{X}}_k = \mathbf{Z}_k \mathbf{W}_k^T + \boldsymbol{\mu}$$
where $\mathbf{Z}_k$ are the scores, $\mathbf{W}_k$ are the eigenvectors, and $\boldsymbol{\mu}$ is the feature mean vector.

The Mean Squared Error (MSE) across all $130 \times 54,675 = 7,107,750$ matrix entries was computed for nine representative component counts:

| Retained Components ($k$) | Reconstruction MSE | Variance Captured (%) | Error Reduction vs. $k=2$ (%) |
| :---: | :---: | :---: | :---: |
| **2** | 0.349449 | 30.66% | Baseline (0.0%) |
| **5** | 0.246264 | 51.13% | 29.53% |
| **10** | 0.186880 | 62.92% | 46.52% |
| **20** | 0.132560 | 74.45% | 62.07% |
| **30** | 0.102530 | 81.33% | 70.66% |
| **50** | 0.063881 | 89.96% | 81.72% |
| **75** | 0.033381 | 94.88% | 90.45% |
| **100** | 0.013422 | 97.97% | 96.16% |
| **129** | **0.000000** | **100.00%** | **100.00%** |

### Reconstruction Insights:
- **Monotonic Convergence:** In-sample reconstruction MSE decreases strictly monotonically as $k$ increases, matching the mathematical property of orthogonal Eckart-Young-Mirsky matrix approximations.
- **Rapid Initial Decay:** Increasing $k$ from 2 to 10 reduces reconstruction error by nearly half ($0.349449 \rightarrow 0.186880$), reflecting the high variance captured by the leading components.
- **Numerically Near-Zero Error at $k = 129$:** At $k = 129$, the reconstruction MSE reaches numerically near-zero error ($0.000000$ to six decimal places, within machine precision $\approx 10^{-30}$), confirming that 129 orthogonal components span the centered linear subspace of the 130 samples without information loss.

---

## 5. Scientific Limitations and Academic Scope

1. **In-Sample Reconstruction:** The reconstruction errors and variance proportions reported here are in-sample exploratory metrics. They quantify how well the PCA basis represents the specific 130 samples used to compute the eigenvectors, not generalizability to unobserved cohorts.
2. **Unsupervised Objective vs. Class Discrimination:** PCA maximizes total geometric variance, regardless of whether that variance distinguishes disease classes or represents shared physiological, technical, laboratory, or batch effects. High variance does not guarantee high classification accuracy, nor does low variance imply lack of diagnostic utility.
3. **Linear Combinations vs. Biomarkers:** Each principal component is a linear combination of all 54,675 probe sets. A principal component cannot be treated as an individual biomarker, gene, or causal disease mechanism.
4. **Cohort Size ($N = 130$):** In high-dimensional biology ($P \gg N$), empirical covariance estimates are subject to sampling variability. The sample size of 130 is characteristic of clinical microarray repositories but requires caution against premature clinical extrapolation.

---

## 6. Connection to Upcoming Experiments

This analysis establishes the quantitative variance spectrum ([`pca_variance.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/pca_variance.csv)) and reconstruction profile ([`pca_reconstruction.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/pca_reconstruction.csv)). 

These outputs provide the exact empirical basis required for the subsequent formal evaluation of component-retention criteria (95% cumulative explained variance, scree/elbow, and parallel analysis) and downstream classification benchmarking.

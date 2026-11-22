# Intrinsic Dimensionality Estimation Summary Report

**Project Title:** Reducing High-Dimensional Biomedical Data for Early Disease Signals  
**Stage:** Unsupervised Geometric and Spectral Intrinsic Dimensionality Estimation  
**Dataset:** `Brain_GSE50161.csv` (130 samples, 54,675 gene-expression probe sets, 5 tissue classes)  
**Output Files:**
- Notebook: [`notebooks/07_intrinsic_dimensionality.ipynb`](file:///c:/LPU/SEM5/Unsupervised/Project/notebooks/07_intrinsic_dimensionality.ipynb)
- Primary Summary Metrics: [`results/intrinsic_dimensionality.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/intrinsic_dimensionality.csv)
- Sensitivity Analysis Benchmarks: [`results/intrinsic_dimensionality_sensitivity.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/intrinsic_dimensionality_sensitivity.csv)
- Figures:
  - Intrinsic Dimensionality Comparison: [`results/figures/intrinsic_dimensionality_comparison.png`](file:///c:/LPU/SEM5/Unsupervised/Project/results/figures/intrinsic_dimensionality_comparison.png)
  - Nearest-Neighbor and TwoNN Sensitivity: [`results/figures/intrinsic_dimensionality_neighbors.png`](file:///c:/LPU/SEM5/Unsupervised/Project/results/figures/intrinsic_dimensionality_neighbors.png)
  - Intrinsic Dimension vs. PCA Retention Comparison: [`results/figures/intrinsic_dimensionality_pca_comparison.png`](file:///c:/LPU/SEM5/Unsupervised/Project/results/figures/intrinsic_dimensionality_pca_comparison.png)

---

## 1. Executive Summary and Objectives

In this phase of our research, we estimated the **intrinsic dimensionality (ID)** of the high-dimensional brain tissue gene-expression dataset (`Brain_GSE50161`).

While each biological sample is characterized by $P = 54,675$ expression probe measurements, the samples do not fill this vast 54,675-dimensional ambient space uniformly. In biological systems, transcriptomic co-regulation and shared cellular pathways are frequently hypothesized to introduce massive statistical collinearity, constraining observable expression profiles to a substantially lower-dimensional manifold. However, whether and to what degree a low-dimensional manifold exists must be evaluated mathematically rather than assumed.

The primary objectives of this stage were to:
1. Estimate the effective underlying dimensionality using three distinct mathematical paradigms:
   - **Method A — Participation Ratio ($D_{\mathrm{PR}}$):** Global spectral variance concentration derived from the PCA eigenvalue spectrum.
   - **Method B — Levina–Bickel Maximum Likelihood Estimation (MLE):** Local geometric scaling of nearest-neighbor distance ratios across varying neighborhood sizes ($k \in \{5, 8, 10, 15, 20\}$), evaluating both the sample arithmetic mean of local estimates and the pooled (harmonic mean) MLE estimator.
   - **Method C — Two-Nearest-Neighbors (TwoNN):** Minimal-neighborhood ratio regression through the origin ($r_2 / r_1$), evaluated on the full valid sample cohort ($N=129$) and a 90% trimmed subset ($N=116$).
2. Numerically verify that Euclidean distances in the original 54,675-dimensional space are isometrically preserved in the complete 129-dimensional PCA score representation without component truncation or whitening.
3. Compare these intrinsic dimensionality estimates against the linear PCA component retention thresholds from Phase 5 ($k=14$ for Scree Elbow, $k=17$ for Parallel Analysis, $k=85$ for 95% variance) and Phase 6 cross-validation ($k \approx 13.6$ for Elbow, $k \approx 14.4$ for Parallel Analysis).
4. Evaluate how intrinsic manifold geometry relates to downstream classification performance and document the methodological and sample-size boundaries of intrinsic dimensionality estimation in small biomedical cohorts.

---

## 2. Dataset and Preprocessing Protocol

- **Cohort Size ($N$):** 130 human brain tissue samples.
- **Ambient Dimensionality ($P$):** 54,675 gene-expression probe sets ($P / N \approx 420.6\times$).
- **Histological Classes:** Five categories (`ependymoma`: 46, `glioblastoma`: 34, `medulloblastoma`: 22, `pilocytic_astrocytoma`: 15, `normal` control: 13).
- **Measurement Scale:** Consistent with all prior stages, analysis was conducted on the original transformed/normalized expression measurements with internal feature mean-centering ($\mathbf{x}_i - \boldsymbol{\mu}$) and no `StandardScaler`.
- **Rank Constraint:** Because $N = 130$, the centered feature matrix has mathematical rank at most $\min(N - 1, P) = 129$.
- **Strictly Unsupervised Execution:** Histological tissue class labels were strictly excluded from all distance calculations, nearest-neighbor searches, eigenvalue extractions, and dimension estimates.

---

## 3. Expression Geometry and Euclidean Distance Preservation

Nearest-neighbor distance calculations in ambient 54,675-dimensional space can incur substantial computational overhead. Because Principal Component Analysis without whitening is an exact orthogonal basis rotation of the centered feature space:
$$\mathbf{X}_{\text{centered}} = \mathbf{Z} \mathbf{W}^T$$
where $\mathbf{W} \in \mathbb{R}^{129 \times 54675}$ is an orthonormal matrix ($\mathbf{W} \mathbf{W}^T = \mathbf{I}_{129}$), the pairwise Euclidean distance between any two samples $a$ and $b$ is mathematically invariant:
$$\|\mathbf{x}_a - \mathbf{x}_b\|_2^2 = \|(\mathbf{z}_a - \mathbf{z}_b) \mathbf{W}^T\|_2^2 = \|\mathbf{z}_a - \mathbf{z}_b\|_2^2$$

To ensure rigorous numerical validity, we verified this distance invariance across all $\binom{130}{2} = 8,385$ pairwise sample distances:
- **Maximum Absolute Pairwise Distance Discrepancy:** **$3.2117 \times 10^{-12}$**
- **Mean Absolute Pairwise Distance Discrepancy:** **$6.0218 \times 10^{-13}$**

*Important Methodological Safeguard:* All 129 nonzero components were retained without whitening and without truncation for the primary intrinsic dimensionality estimates. Truncating to 14, 17, or 85 components here would have artificially pre-constrained the geometry being evaluated.

---

## 4. Primary Intrinsic Dimensionality Results

The primary estimates from all three methodologies and relevant PCA reference benchmarks from [`results/intrinsic_dimensionality.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/intrinsic_dimensionality.csv) are summarized below:

| Paradigm | Method | Configuration | Estimated Dimension | Theoretical Interpretation |
| :--- | :--- | :--- | :---: | :--- |
| **Spectral Dispersion** | **Participation Ratio** | Full PCA Spectrum (129 components) | **14.5447** | Effective number of orthogonal axes required to span global linear variance |
| **Local Geometric** | **Levina–Bickel MLE (Local Mean)** | $k = 10$ Nearest Neighbors (Arithmetic Mean) | **11.7162** | Sample arithmetic mean of local Poisson log-ratio estimators (SD: 7.8220) |
| **Local Geometric** | **Levina–Bickel MLE (Pooled)** | $k = 10$ Nearest Neighbors (Harmonic Mean) | **8.1145** | Joint pooled log-ratio estimator across all samples (harmonic mean of local estimates) |
| **Local Geometric** | **TwoNN (Full)** | Full Valid Points ($N=129$, Origin-Constrained) | **10.9060** | Minimal neighborhood ($r_2 / r_1$) Pareto scaling across all valid points |
| **Local Geometric** | **TwoNN (90% Trimmed)** | Upper 10% Ratios Excluded ($N=116$, Origin-Constrained) | **11.7331** | TwoNN fit on first 90% quantile of distance ratios mitigating right-tail boundary effects |
| *PCA Retention Reference* | Scree Elbow | Full Dataset (Chord Method) | **14.0000** | Geometric transition point between major signal and trailing components |
| *PCA Retention Reference* | Parallel Analysis | Full Dataset (Monte Carlo 95th Percentile) | **17.0000** | Components exceeding randomized permutation eigenvalue thresholds |
| *PCA Retention Reference* | 95% Variance | Full Dataset ($\ge 95\%$ Cumulative Variance) | **85.0000** | Number of components required to capture 95% total in-sample variance |
| *PCA Cross-Validation* | Scree Elbow | 5-Fold Stratified CV Mean | **13.6000** | Mean component count across training folds (SD: 0.8944) |
| *PCA Cross-Validation* | Parallel Analysis | 5-Fold Stratified CV Mean | **14.4000** | Mean component count across training folds (SD: 0.5477) |
| *PCA Cross-Validation* | 95% Variance | 5-Fold Stratified CV Mean | **69.4000** | Mean component count across training folds (SD: 0.5477) |

---

## 5. Detailed Methodological Analysis and Sensitivity

### Method A — Participation Ratio ($D_{\mathrm{PR}}$)

The Participation Ratio was calculated directly from the verified sample covariance eigenvalues $\lambda_i$ in [`results/pca_variance.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/pca_variance.csv):
$$D_{\mathrm{PR}} = \frac{\left(\sum_{i=1}^{129} \lambda_i\right)^2}{\sum_{i=1}^{129} \lambda_i^2} = \frac{1}{\sum_{i=1}^{129} p_i^2} = \mathbf{14.5447}$$

- **Spectral Interpretation:** Rather than estimating the topological dimension of a curved data manifold, $D_{\mathrm{PR}}$ measures the effective number of orthogonal axes required to span the dataset's total variance under linear projection. If variance were spread uniformly across all 129 components, $D_{\mathrm{PR}} = 129$; if concentrated entirely in PC1, $D_{\mathrm{PR}} = 1$. The observed value of **14.54** indicates that the global variance distribution is effectively concentrated in approximately 14 to 15 orthogonal directions.
- **Diagnostic Truncation Sensitivity:** When computed on truncated eigenvalue subsets (as diagnostic checks, not independent estimates):
  - First 14 components: $D_{\mathrm{PR}} = 6.9838$
  - First 17 components: $D_{\mathrm{PR}} = 7.5357$
  - First 85 components: $D_{\mathrm{PR}} = 13.1807$  
  These diagnostics demonstrate that the leading 14–17 components alone capture a highly concentrated variance core ($D_{\mathrm{PR}} \approx 7.0 - 7.5$), while the full 129-component spectrum stabilizes at $14.54$.

### Method B — Levina–Bickel Maximum Likelihood Estimation (MLE)

The Levina–Bickel local estimator was applied across neighborhood sizes $k \in \{5, 8, 10, 15, 20\}$:
$$\hat{\nu}_i(k) = \frac{1}{k-1} \sum_{j=1}^{k-1} \log\left(\frac{T_k(x_i)}{T_j(x_i)}\right), \quad \hat{m}_i(k) = \frac{1}{\hat{\nu}_i(k)}$$

From [`results/intrinsic_dimensionality_sensitivity.csv`](file:///c:/LPU/SEM5/Unsupervised/Project/results/intrinsic_dimensionality_sensitivity.csv):

| Neighborhood Size ($k$) | Local Arithmetic Mean ($\hat{m}_{\text{mean}}$) | Sample SD (`ddof=1`) | Standard Error (SEM) | Pooled / Harmonic MLE ($\hat{m}_{\text{pooled}}$) | Numerical Discrepancy ($\Delta$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$k = 5$** | **15.4118** | 14.9956 | 1.3152 | **9.1035** | 6.3083 |
| **$k = 8$** | **12.6166** | 8.8656 | 0.7776 | **8.2407** | 4.3759 |
| **$k = 10$** | **11.7162** | 7.8220 | 0.6860 | **8.1145** | 3.6017 |
| **$k = 15$** | **10.9932** | 6.7623 | 0.5931 | **8.2017** | 2.7915 |
| **$k = 20$** | **10.0223** | 4.8684 | 0.4270 | **8.2195** | 1.8028 |

#### Mathematical Cause of the Numerical Disagreement Between Aggregation Rules:
1. **Mathematical Structure:** The pooled estimator $\hat{m}_{\text{pooled}}(k) = \left[ \frac{1}{N} \sum_{i=1}^N \hat{\nu}_i(k) \right]^{-1} = \left[ \frac{1}{N} \sum_{i=1}^N \frac{1}{\hat{m}_i(k)} \right]^{-1}$ is mathematically the **harmonic mean** of the local estimates $\hat{m}_i(k)$.
2. **AM–HM Inequality:** By Jensen's inequality (the arithmetic mean–harmonic mean inequality), for any collection of positive numbers that are not strictly identical, the harmonic mean is strictly less than the arithmetic mean ($\text{HM} < \text{AM}$).
3. **Local Sampling Variance:** In this small dataset ($N=130$) with high ambient dimensions, sample sparsity causes high variance in local distance ratios across samples (e.g., sample SD of local estimates is 15.00 at $k=5$ and 7.82 at $k=10$). Samples that happen to have very closely spaced $k$-th neighbors produce small $\hat{\nu}_i$, resulting in large local estimates $\hat{m}_i$ that pull the arithmetic mean upward to **10.02–15.41**. Conversely, the pooled estimator averages the log-ratios $\hat{\nu}_i$ directly before inversion, effectively dampening extreme local spikes and stabilizing between **8.11 and 9.10**.
4. **Academic Implication:** Neither aggregation is universally "correct"; rather, this disagreement underscores that local MLE dimension estimates are sensitive to the chosen aggregation rule in small, sparse sample regimes.

### Method C — Two-Nearest-Neighbors (TwoNN)

The TwoNN estimator models the Pareto distribution of the ratio $\mu = r_2 / r_1$ via Ordinary Least Squares through the origin:
$$-\log(1 - F(\mu)) = d \log(\mu)$$

#### Explicit Fitting Protocol and Point Accounting:
1. **Distance Ratios:** For all $N = 130$ samples, the ratio $\mu_i = r_2(x_i) / r_1(x_i)$ was computed and sorted: $\mu_{(1)} \le \dots \le \mu_{(130)}$. Values ranged from $1.000068$ to $1.593560$.
2. **Empirical CDF Definition:** $F(\mu_{(i)}) = i / N$ for ranks $i = 1, \dots, 129$.
3. **Endpoint Exclusion:** The final sample ($i = 130$) yields $F = 130/130 = 1.0$, which is excluded because $-\log(1 - 1) = -\log(0)$ is mathematically undefined. This leaves exactly **$N - 1 = 129$ valid points** for linear regression.
4. **Full Cohort Fit ($N=129$ valid points):**  
   - Origin-constrained slope: **$d = 10.9060$**  
   - Unconstrained regression: $\text{slope} = 10.4115$, $\text{intercept} = 0.0885$ (close to theoretical origin $(0,0)$).
5. **90% Trimming Sensitivity Fit ($N=116$ points):**  
   - Retaining the first $\lfloor 0.90 \times 129 \rfloor = 116$ points (excluding the 13 largest ratios, i.e., the upper 10%) yielded an origin-constrained slope of **$d = 11.7331$** ($\text{unconstrained slope} = 11.3517$, $\text{intercept} = 0.0394$).
6. **Sensitivity Interpretation:** Trimming the upper 10% of ratios slightly increases the estimated dimension from **10.91** to **11.73**, indicating modest right-tail boundary effects where sample sparsity slightly flattens the Pareto slope.

---

## 6. Synthesis: Intrinsic Dimensionality vs. PCA Retention and Classification

### Broad Compatibility, Not Mathematical Proof

Across the evaluated methods, the effective dimensionality estimates span a range from **8.1 to 15.4**:
- **TwoNN:** **10.91 – 11.73**
- **Levina–Bickel MLE (Local Mean):** **10.02 – 15.41** across $k \in \{5, \dots, 20\}$
- **Levina–Bickel MLE (Pooled Harmonic Mean):** **8.11 – 9.10** across $k \in \{5, \dots, 20\}$
- **Participation Ratio:** **14.54**

These estimates are **broadly compatible** with the compact PCA representations identified in Phase 5 ($k=14$ for Scree Elbow, $k=17$ for Parallel Analysis) and Phase 6 cross-validation ($k \approx 13.6$ for Elbow, $k \approx 14.4$ for Parallel Analysis). However, broad compatibility **does not mathematically validate** their exact component counts. Intrinsic dimensionality measures continuous local geometric scaling or global spectral concentration, whereas PCA retention criteria apply specific variance-cutoff, geometric-elbow, or randomized-permutation rules.

### Distinction Between Manifold Dimension and Predictive Retention

In Phase 6 cross-validation, the relationship between dimensionality and classification performance revealed important practical boundaries:
1. **Compact Representations Capture Primary Subspace:**  
   Retaining ~14 components (Scree Elbow: 13.6, Parallel Analysis: 14.4) achieved **$>91.8\%$ balanced accuracy** and **$>93.0\%$ overall accuracy** (121/130 correct out-of-fold predictions). This demonstrates that the compact subspace broadly aligns with the primary directions separating the major histological classes.
2. **Performance of the 95% Variance Benchmark:**  
   Among the three evaluated PCA retention methods, the **95% cumulative variance criterion** ($k \approx 69.4$ in cross-validation, 85 on the full dataset) was the specific configuration that matched the all-features baseline (**96.65% balanced accuracy**, 126/130 correct predictions).
3. **No Claim of Minimum Feature Count:**  
   We do not claim that 69 components represent the mathematical minimum necessary for baseline-equivalent classification, nor that specific biological signals reside exclusively in components 15–70. We observe simply that among the discrete criteria tested, the 95% variance model preserved enough residual variation to resolve the five borderline cases that were misclassified under the compact ~14-component models.

---

## 7. Academic Discussion and Methodological Limitations

1. **Collinearity vs. Causal Biological Mechanisms:**  
   While biological transcriptomic co-regulation and shared signaling pathways are commonly hypothesized to produce high collinearity, our analysis evaluates only the statistical and geometric properties of the measured expression matrix. It does not establish causal biological mechanisms or specific transcriptional networks.
2. **Method-Dependent Estimates vs. Definitive Dimension:**  
   We avoid claims that the "true biological dimensionality is proven to be X." Intrinsic dimensionality is not an absolute constant; rather, it is an empirical estimate that depends heavily on the chosen mathematical formulation (spectral vs. geometric), the neighborhood scale ($k$), the aggregation rule (arithmetic vs. harmonic mean), and sample-size constraints.
3. **Cohort Size and Rank Constraint:**  
   Because $N = 130$, the observable rank of the centered expression matrix is strictly limited to 129. While our analysis captures the geometry present within this specific cohort, a larger biological sample might reveal additional axes of variation currently obscured by finite sampling.
4. **Cluster Structure vs. Uniform Manifold Assumptions:**  
   Both Levina–Bickel MLE and TwoNN assume that observations are sampled from a locally homogeneous Poisson process on a continuous manifold. In this multi-class brain tissue dataset, samples form discrete clusters representing distinct histological tumor types. The presence of inter-cluster gaps violates the continuous manifold assumption and contributes to the observed sensitivity across neighborhood sizes $k$.
5. **Absence of Longitudinal Early-Stage Labels:**  
   The `Brain_GSE50161` dataset comprises established post-surgical histological tumor categories (`ependymoma`, `glioblastoma`, `medulloblastoma`, `pilocytic_astrocytoma`, and `normal`). It does not contain pre-symptomatic or longitudinal early-disease labels. Therefore, these dimensional estimates must not be interpreted as validated early-detection biomarkers.
6. **No Biomarker Causality:**  
   An estimated dimension of ~8–15 is a property of the joint multivariate distribution of probe measurements; it does not identify specific oncogenes or therapeutic targets.

---

## 8. Conclusion

Phase 7 evaluated the effective dimensionality of the `Brain_GSE50161` dataset across multiple independent mathematical paradigms:
1. **Isometric Distance Invariance Verified:** Pairwise Euclidean distances in the 129-dimensional complete PCA score space match the 54,675-dimensional feature space to within $3.21 \times 10^{-12}$, validating the use of the complete score matrix for efficient distance evaluation without informational loss.
2. **Method-Dependent Effective Dimensionality:** Across spectral and geometric methods, the effective dimensionality of the dataset is estimated to lie between **8.1 and 15.4 dimensions** depending on neighborhood size, trimming, and aggregation choice:
   - TwoNN: **10.91** (full, $N=129$) and **11.73** (90% trimmed, $N=116$).
   - Levina–Bickel MLE: **10.02 – 15.41** (local arithmetic mean across $k=5..20$) vs. **8.11 – 9.10** (pooled harmonic mean).
   - Participation Ratio: **14.54** (effective spectral variance concentration).
3. **Broad Compatibility with Compact PCA:** These estimates are broadly compatible with compact PCA component representations (~14–17 components) evaluated in earlier phases, though they do not mathematically validate specific retention cutoffs.
4. **Predictive Performance Context:** In Phase 6 cross-validation, retaining ~14 components achieved $>91.8\%$ balanced accuracy, while the 95% variance criterion ($k \approx 69.4$ components) was the evaluated method that matched the all-features baseline classification performance.

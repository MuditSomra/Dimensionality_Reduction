# Academic Research Report: Phase 1 — Dataset Exploration and Understanding

**Project Title:** Reducing High-Dimensional Biomedical Data for Early Disease Signals  
**Target Dataset:** `Brain_GSE50161.csv` (Affymetrix Gene Expression Microarray)  
**Phase:** Phase 1 — Exploratory Data Analysis and Baseline Characterization  
**Status:** Completed  
**Author / Research Team:** Academic Research Team  
**Date:** November 2026  

---

## 1. Executive Summary

This report documents the exhaustive exploratory investigation of the biomedical transcriptomic dataset `Brain_GSE50161.csv`, conducted as Phase 1 of our academic research project. The primary objective of this project is to investigate how high-dimensional biomedical data can be reduced while preserving important statistical information and downstream disease-class discrimination.

Phase 1 establishes the baseline structural, distributional, and phenotypic characteristics of the dataset before applying any dimensionality reduction algorithms or predictive models.

### Key Empirical Findings:
1. **Severe High Dimensionality ($P \gg N$):** The dataset consists of $N = 130$ biological samples and $P = 54,675$ gene-expression features (Affymetrix probe sets). The dimensionality ratio is $P / N = 420.57 : 1$.
2. **Phenotypic Composition:** The samples encompass 5 distinct neurological tissue classes (4 primary brain tumor subtypes and 1 normal tissue control): `ependymoma` ($46$), `glioblastoma` ($34$), `medulloblastoma` ($22$), `pilocytic_astrocytoma` ($15$), and `normal` ($13$).
3. **Class Imbalance:** Moderate class imbalance exists ($3.54 : 1$ ratio between majority `ependymoma` and minority `normal` controls). Normal non-tumor controls constitute exactly $10.00\%$ of the cohort.
4. **Flawless Technical Data Quality:** There are zero missing values ($0/7,107,750$ cells), zero duplicate rows, zero duplicate sample identifiers, zero duplicate feature names, zero infinite values, and zero strictly constant features.
5. **Expression Distribution:** Expression intensities span from $2.7408$ to $14.9283$ with a global mean of $7.1292$, median of $6.8775$, and standard deviation of $2.1033$. This unimodal, bell-shaped distribution with compact dynamic range is empirically consistent with $\log_2$-transformed normalized hybridization signals.

---

## 2. Dataset Context and Provenance

- **Accession ID:** NCBI Gene Expression Omnibus (GEO) GSE50161.
- **Profiling Platform:** Affymetrix Human Genome U133 Plus 2.0 Array (Platform GPL570), covering over 54,000 transcript probe sets representing annotated human genes.
- **Original Study:** Griesinger et al. (2013), *"Characterization of distinct immunophenotypes across pediatric brain tumor types,"* Journal of Neuro-Oncology.
- **Benchmark Usage:** Frequently curated in biomedical benchmark repositories (e.g., CuMiDa — Curated Microarray Database) for multi-class oncology classification and transcriptomic biomarker discovery.
- **Specimens:** Total of 130 human surgical tissue specimens collected across clinical oncology programs and control post-mortem/resection normal brain tissue.

---

## 3. Structural Profile and Dimensions

| Structural Property | Observed Value | Academic Interpretation |
| :--- | :--- | :--- |
| **Total Rows ($N$)** | $130$ | Total number of biological patient/control tissue samples |
| **Total Columns ($M$)** | $54,677$ | Composed of 1 sample ID, 1 target label, and 54,675 probe features |
| **Sample Identifier Column** | `samples` | Numerical integer IDs (range 834 to 963), 130 unique values |
| **Target Label Column** | `type` | String object containing histological/clinical classification |
| **Feature Columns ($P$)** | $54,675$ | Numerical float64 continuous expression intensities |
| **Dimensionality Ratio ($P/N$)**| $420.57 : 1$ | Severe "curse of dimensionality" regime |
| **Total Feature Data Points** | $7,107,750$ | $130 \times 54,675$ total gene-expression intensity values |
| **Memory Footprint** | $\approx 54.26$ MB | Fully loadable into RAM for in-memory matrix operations |

> **Critical Methodological Guardrail:** The sample identifier (`samples`) and disease target label (`type`) were isolated from the feature matrix. At no point are these metadata columns treated as numerical features, which would otherwise induce catastrophic data leakage.

---

## 4. Target Class Distribution and Phenotypic Balance

The target variable `type` partitions the 130 samples into five distinct histological brain tissue classes:

| Class Label | Clinical / Biological Category | Sample Count ($n$) | Percentage ($\%$) | Imbalance Ratio (vs. Normal) |
| :--- | :--- | :---: | :---: | :---: |
| `ependymoma` | Glial tumor arising from ependymal cells | 46 | $35.38\%$ | $3.54 : 1$ |
| `glioblastoma` | Grade IV aggressive primary astrocytoma | 34 | $26.15\%$ | $2.62 : 1$ |
| `medulloblastoma` | Malignant pediatric embryonal tumor | 22 | $16.92\%$ | $1.69 : 1$ |
| `pilocytic_astrocytoma` | Low-grade (WHO Grade I) pediatric astrocytoma | 15 | $11.54\%$ | $1.15 : 1$ |
| `normal` | Non-tumor healthy brain tissue control | 13 | $10.00\%$ | $1.00 : 1$ |
| **Total** | **Combined Cohort** | **130** | **$100.00\%$** | — |

### Imbalance Analysis & Diagnostic Ramifications:
- **Moderate Imbalance:** While no single class constitutes $>50\%$ of the data, the majority class (`ependymoma`) contains more than 3.5 times the samples of the minority class (`normal`).
- **The "Accuracy Paradox":** In multi-class classification, a naive classifier predicting `ependymoma` for all samples would achieve $>35\%$ raw accuracy despite failing completely on normal healthy brain samples.
- **Methodological Requirements for Phase 2 & 3:**
  1. All train/test data splitting must utilize **Stratified K-Fold** cross-validation to guarantee that all 5 classes (especially the 13 normal samples) are proportionally represented in training and validation folds.
  2. Evaluation metrics must prioritize **Macro-averaged F1-Score**, **Balanced Accuracy**, and **Multi-Class Confusion Matrices** over raw overall accuracy.

---

## 5. Data Quality and Integrity Audit

A comprehensive diagnostic audit was executed across all samples and features:

| Quality Dimension | Test Applied | Result | Evaluation |
| :--- | :--- | :---: | :--- |
| **Missing Values (Entire DataFrame)** | `df.isnull().sum().sum()` | **0** | Perfect completeness ($100\%$) |
| **Missing Values (Per Feature)** | `(df[features].isnull().sum() > 0).sum()` | **0** | No imputation required |
| **Duplicate Complete Rows** | `df.duplicated().sum()` | **0** | No repeated sample records |
| **Duplicate Sample Identifiers** | `df['samples'].duplicated().sum()` | **0** | All sample IDs are strictly unique |
| **Duplicate Feature Headers** | `len(cols) - len(set(cols))` | **0** | All 54,675 probe IDs are unique |
| **Finite Numeric Verification** | `np.isfinite(X).all()` | **True** | No `NaN`, `Inf`, or `-Inf` values |
| **Strictly Constant Features** | `(feature_variances == 0.0).sum()` | **0** | No invariant flat-line features |
| **Near-Constant Features** | `(feature_variances < 1e-4).sum()` | **0** | All features exhibit measurable variance |

> **Compliance with Academic Guidelines:** In this exploratory phase, **no samples or features have been removed or modified**. The raw dataset is preserved in its authentic state.

---

## 6. Global and Feature-Level Statistical Distribution

To understand the mathematical properties of the transcriptomic measurements, we analyzed the global distribution of the $7,107,750$ values as well as the per-feature statistics across all 130 samples:

| Statistical Metric | Observed Value |
| :--- | :---: |
| **Global Minimum** | $2.7408$ |
| **25th Percentile ($Q_1$)** | $5.5735$ |
| **Global Median** | $6.8775$ |
| **Global Mean** | $7.1292$ |
| **75th Percentile ($Q_3$)** | $8.5594$ |
| **Global Maximum** | $14.9283$ |
| **Global Standard Deviation ($\sigma$)** | $2.1033$ |
| **Interquartile Range ($IQR$)** | $2.9859$ |
| **Mean of Feature Means** | $7.1292$ |
| **Mean of Feature Standard Deviations** | $0.6239$ |
| **Median Feature Variance** | $0.2997$ |
| **Minimum Feature Variance** | $0.009961$ |
| **Maximum Feature Variance** | $12.8541$ |

### Interpretation:
1. **Dynamic Range & Log Scale:** The values span from $2.74$ to $14.93$, with 50% of all values tightly bounded within $[5.57, 8.56]$. Raw microarray fluorescence intensities span from $0$ to $65,535$ ($2^{16}$) and exhibit severe exponential skewness. The observed distribution is compact, bell-shaped, and symmetric around $\approx 7.0$, which is consistent with $\log_2$-transformed expression intensities ($2^{14.93} \approx 31,000$). However, because specific preprocessing documentation is not attached to the CSV file, we do not assume any particular normalization pipeline (such as RMA or MAS5).
2. **Feature Variance Dispersion:** Individual feature variances span from $0.00996$ to $12.8541$, with a median variance of $0.2997$. While filtering low-variance features in Phase 2 can reduce computational complexity for algorithms like PCA, we note that low variance does not necessarily mean a feature is biologically unimportant; some essential housekeeping or tightly regulated genes naturally maintain stable expression levels across tissues.
3. **Probe Sets vs. Unique Genes:** The $54,675$ features represent Affymetrix microarray probe sets (e.g., `1007_s_at`). Probe sets do not map one-to-one to unique human genes, as some genes are targeted by multiple probe sets, and some probe sets correspond to internal hybridization controls (e.g., `AFFX-...`).

---

## 7. Visual Exploratory Analysis and Figure Catalog

Three publication-quality figures were generated and saved into `results/figures/`:

### Figure 1: Class Distribution Bar Chart
- **File:** `results/figures/class_distribution.png`
- **Visualization:** A vertical bar chart with distinct color assignments for each of the five disease classes, annotated with absolute sample counts and relative cohort percentages.
- **Insight:** Highlights the multi-class nature of the cohort and visually demonstrates the 3.5:1 ratio between `ependymoma` and `normal` controls.

### Figure 2: Global Gene-Expression Distribution
- **File:** `results/figures/expression_distribution.png`
- **Visualization:** Kernel Density Estimate (KDE) and density histogram of expression values across all samples, overlaid with dashed lines denoting the Global Mean ($7.13$) and Global Median ($6.88$).
- **Insight:** Confirms a smooth, unimodal distribution with a slight positive tail, verifying that the values reside in a well-behaved $\log_2$ continuous space without extreme outlier spikes or negative values.

### Figure 3: Representative Gene Feature Boxplots
- **File:** `results/figures/feature_boxplots.png`
- **Visualization:** Boxplots for 9 representative Affymetrix probe sets selected across three expression tiers (3 with low average values, 3 with medium average values, and 3 with high average values).
- **Insight:** Illustrates that different probe sets have different baseline expression levels and variable spread across the 130 samples. Some probe sets show tight distributions across samples, while others show wider spread.

---

## 8. Academic Limitations and Research Constraints

To ensure academic integrity, the following limitations are formally documented:
1. **Sample Scarcity vs. Dimensionality ($N \ll P$):** With only $130$ samples representing $5$ distinct conditions, statistical power for detecting subtle non-linear manifold structures is constrained. Generalization estimates must be interpreted with caution.
2. **Normal Control Cohort Size ($N = 13$):** While having non-tumor control tissue is an important asset for studying healthy-vs-tumor differences, $13$ samples represent a small cohort of baseline human brain transcriptomes.
3. **Array Technology vs. RNA-Seq:** GSE50161 is based on the Affymetrix HG-U133 Plus 2.0 microarray platform. While probe hybridization signals are well-established, microarray technology has lower dynamic range and higher background noise compared to modern RNA sequencing.
4. **No Unsupported Clinical Claims:** This study focuses on algorithmic dimensionality reduction and statistical class separability. We make no claims of direct clinical diagnostic utility.

---

## 9. Recommendations and Considerations for Phase 2

Based on the empirical findings of Phase 1, we note the following considerations for **Phase 2 (Data Preprocessing and Feature Preparation)**:

1. **Investigating Feature Variance:**
   - Out of $54,675$ features, the median feature variance across samples is $0.2997$.
   - In Phase 2, we can test whether filtering low-variance features helps reduce computation time. However, feature filtering should be tested empirically rather than assuming low-variance genes are unimportant.
2. **Feature Scaling (Standardization):**
   - Different probe sets operate at different average expression levels ($2.7$ to $14.9$).
   - We should test whether standardizing features ($Z$-score scaling to mean 0, variance 1) helps downstream linear (PCA) and non-linear (t-SNE/UMAP) methods, or if keeping the relative log-expression magnitudes is advantageous.
3. **Data Splitting Architecture:**
   - Implement a strictly stratified train/test split (e.g., 80% train, 20% test, with Stratified K-Fold cross-validation on train) to preserve representation of the minority normal class (10%).
   - All transformations (scalers, variance filters) must be fit **only on training folds** and applied transform-only to validation/test folds to prevent data leakage.

---

## 10. Phase 1 Sign-Off

Phase 1 has been executed in full compliance with research principles, beginner-friendly reproducibility requirements, and academic guidelines.

- Primary exploration notebook: `notebooks/01_data_exploration.ipynb`
- Saved figure artifacts: `results/figures/`
- Comprehensive report: `results/dataset_exploration_report.md`

**Status:** Awaiting supervisor review and formal approval before Phase 2.

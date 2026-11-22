# Reducing High-Dimensional Biomedical Data for Early Disease Signals

An academic research project investigating how high-dimensional biomedical data can be reduced while preserving important statistical information and downstream disease-class discrimination.

---

## Academic Context and Research Focus

- **Domain:** Bioinformatics, Computational Oncology, and Unsupervised Machine Learning.
- **Problem Statement:** Biomedical transcriptomics suffers from the **curse of dimensionality** ($P \gg N$). For instance, in our benchmark dataset (`Brain_GSE50161.csv`), $N = 130$ patient samples are characterized across $P = 54,675$ gene-expression features (a feature-to-sample ratio of $420.57 : 1$).
- **Core Research Objective:** Systematically evaluate and compare linear (e.g., PCA) and non-linear (e.g., t-SNE, UMAP) dimensionality reduction paradigms to determine how effectively latent biological structures and subtle disease discrimination signals are preserved under severe dimensionality constraints.

---

## Repository Structure

```text
biomedical-dimensionality-reduction/
│
├── data/
│   └── raw/
│       └── Brain_GSE50161.csv         # Raw Affymetrix microarray transcriptomic dataset
│
├── notebooks/
│   └── 01_data_exploration.ipynb     # Phase 1 Primary exploration notebook (fully executable)
│
├── src/                               # Reusable Python modules (Phase 2+)
│
├── dashboard/                         # Streamlit interactive dashboard (Phase 5)
│
├── results/
│   ├── figures/                       # Generated publication figures
│   │   ├── class_distribution.png
│   │   ├── expression_distribution.png
│   │   └── feature_boxplots.png
│   └── dataset_exploration_report.md  # Comprehensive Phase 1 research report
│
├── paper/
│   └── main.tex                       # IEEE conference research paper
│
├── tests/                             # Unit and pipeline tests
│
├── requirements.txt                   # Project Python dependencies
├── README.md                          # Research documentation
└── .gitignore                         # Version control exclusions
```

---

## Phase 1 Deliverables and Summary

Phase 1 establishes the baseline understanding of the dataset before applying any preprocessing, reduction, or predictive models.

### Key Dataset Metrics:
- **Source:** NCBI GEO Accession GSE50161 (Affymetrix Human Genome U133 Plus 2.0 array, Platform GPL570).
- **Samples ($N$):** $130$ biological specimens.
- **Features ($P$):** $54,675$ continuous gene-expression probe sets.
- **Target Classes ($5$):**
  - `ependymoma`: 46 samples ($35.38\%$)
  - `glioblastoma`: 34 samples ($26.15\%$)
  - `medulloblastoma`: 22 samples ($16.92\%$)
  - `pilocytic_astrocytoma`: 15 samples ($11.54\%$)
  - `normal`: 13 samples ($10.00\%$)
- **Data Quality:** Zero missing values, zero duplicates, zero infinite values, zero constant features.
- **Expression Profile:** Continuous $\log_2$-scale distribution spanning $[2.74, 14.93]$ with mean $7.13$ and median $6.88$.

---

## Getting Started

### 1. Environment Setup

Ensure Python 3.10+ (tested with Python 3.12.3) is installed:

```bash
# Clone or navigate to the project directory
cd biomedical-dimensionality-reduction

# Install required dependencies
pip install -r requirements.txt
```

### 2. Running the Phase 1 Notebook

The Phase 1 exploration notebook is self-contained and executable from start to finish:

```bash
# Launch JupyterLab or Notebook
jupyter lab notebooks/01_data_exploration.ipynb

# Alternatively, execute headlessly from the command line:
python -m jupyter nbconvert --execute --inplace notebooks/01_data_exploration.ipynb
```

All figures are automatically regenerated and stored in `results/figures/`.

---

## Academic and Research Governance

To maintain scientific integrity throughout this investigation:
1. The raw dataset (`data/raw/Brain_GSE50161.csv`) is preserved strictly in read-only form.
2. In Phase 1, **no dimensionality reduction** (PCA, t-SNE) was executed, **no classification models** were trained, and **no features were filtered**.
3. All experimental phases require formal supervisor approval before proceeding.

---

## Citation and References

1. Griesinger AM, et al. *"Characterization of distinct immunophenotypes across pediatric brain tumor types."* Journal of Neuro-Oncology, 113(3):379–388, 2013.
2. Feltes P, et al. *"CuMiDa: An extensively curated microarray database for machine learning research in cancer."* Database, 2019.

# Data Preprocessing Summary

**Project Title:** Reducing High-Dimensional Biomedical Data for Early Disease Signals  
**Academic Level:** BTech 3rd-Year Academic Project  
**Associated Notebook:** `notebooks/02_data_preprocessing.ipynb`  
**Shared Utility:** `src/data_utils.py`  
**Dataset:** `Brain_GSE50161.csv`  

---

## 1. Dataset Dimensions and Structure

Using the shared helper function `load_dataset()` from `src/data_utils.py`, the dataset was loaded and partitioned into the feature matrix $X$ and target label vector $y$:

| Structural Dimension | Value | Description |
| :--- | :---: | :--- |
| **Total Samples ($N$)** | $130$ | Individual biological specimens (patient biopsies and healthy controls) |
| **Expression Features ($P$)** | $54,675$ | Affymetrix HG-U133 Plus 2.0 probe sets (continuous $\log_2$ signal intensities) |
| **Feature-to-Sample Ratio ($P / N$)** | $420.57 : 1$ | High-dimensional biomedical regime ($P \gg N$) |
| **Distinct Classes** | $5$ | Four brain tumor subtypes and one normal tissue control |
| **Metadata Exclusion** | Confirmed | Sample IDs (`samples`) and target labels (`type`) are strictly separated from $X$ |

---

## 2. Data Quality Audit Findings

A diagnostic check of the numerical feature matrix $X$ and sample metadata confirmed:

- **Missing Values:** Exactly $0$ missing entries across all $7,107,750$ feature cells ($100\%$ completeness).
- **Data Types:** All $54,675$ feature columns are valid continuous `float64` numbers.
- **Infinite Values:** Zero infinite values ($-\infty$ or $+\infty$).
- **Sample ID Uniqueness:** All $130$ sample identifiers are unique (zero duplicate records).
- **Constant Features:** Zero features exhibit zero variance across samples ($\min(\mathrm{Var}) \approx 0.00996$, $\max(\mathrm{Var}) \approx 12.8541$).
- **Feature Filtering Decision:** In accordance with academic guidelines, no features were automatically dropped. While some probe sets have lower variance, low variance does not imply biological unimportance (e.g. tightly regulated housekeeping genes).

---

## 3. Class-Label Encoding Mapping

Scikit-learn's `LabelEncoder` was applied to convert categorical disease class strings into integer identifiers. The mapping is nominal and does not imply any mathematical ranking:

| Original Class Name | Encoded Value | Sample Count ($n$) | Cohort Percentage ($\%$) |
| :--- | :---: | :---: | :---: |
| `ependymoma` | $0$ | $46$ | $35.38\%$ |
| `glioblastoma` | $1$ | $34$ | $26.15\%$ |
| `medulloblastoma` | $2$ | $22$ | $16.92\%$ |
| `normal` | $3$ | $13$ | $10.00\%$ |
| `pilocytic_astrocytoma` | $4$ | $15$ | $11.54\%$ |
| **Total** | — | **$130$** | **$100.00\%$** |

Original class names are stored in `label_encoder.classes_` to map predictions back to human-readable names during evaluation.

---

## 4. Feature Scaling Considerations and Decisions

We evaluated the distinction between mean centering and unit-variance standardization:

1. **Mean Centering ($x_{ij} - \mu_j$):**
   - Shifts the centroid of each feature to zero without changing its scale or variance.
   - Scikit-learn's `PCA` implementation performs mean centering automatically prior to singular value decomposition (SVD).
2. **Standardization / $Z$-Score Scaling ($z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$):**
   - Forces each feature to have mean $0$ and variance $1$ (`StandardScaler`).
   - For microarray data where all probe sets are already on a comparable $\log_2$ scale, forcing equal variance boosts low-variance background noise and dampens highly variable, differentially expressed genes.
3. **Decision:**
   - **No global standardization:** We do not permanently standardize or save a globally scaled dataset.
   - The choice between unscaled (mean-centered) and standardized representations will be compared experimentally inside cross-validation in upcoming modeling experiments.

---

## 5. Cross-Validation Configuration

To handle the moderate class imbalance and small sample size ($N = 130$), we configured a reproducible stratified 5-fold cross-validation scheme:

- **Algorithm:** `StratifiedKFold`
- **Parameters:** `n_splits=5`, `shuffle=True`, `random_state=42`
- **Partition Ratio:** 80% Training ($104$ samples) and 20% Validation ($26$ samples) per fold.

### Example Fold Distribution (Fold 1):

| Class Label | Total Samples | Training Fold ($n=104$) | Validation Fold ($n=26$) | Val Proportion ($\%$) |
| :--- | :---: | :---: | :---: | :---: |
| `ependymoma` | $46$ | $36$ | $10$ | $21.7\%$ |
| `glioblastoma` | $34$ | $28$ | $6$ | $17.6\%$ |
| `medulloblastoma` | $22$ | $17$ | $5$ | $22.7\%$ |
| `pilocytic_astrocytoma` | $15$ | $12$ | $3$ | $20.0\%$ |
| `normal` | $13$ | $11$ | $2$ | $15.4\%$ |

**Why Stratification is Essential:** Without stratification, random splits could easily isolate 0 or only 1 normal sample in a validation fold, resulting in erratic evaluation. Stratified splitting guarantees that every fold contains adequate representation from all five classes (including the 10% normal control cohort).

---

## 6. Data Leakage Prevention Decisions

To ensure scientific validity and prevent overly optimistic performance estimates:

1. **Strict Train-Only Fitting:**
   - Scaling parameters ($\mu, \sigma$) and dimensionality reduction components (PCA projection vectors) must be fitted **exclusively on the training fold**.
   - Validation and test folds must be transformed using the fitted training parameters (`transform()`).
2. **Use of scikit-learn Pipelines:**
   - Upcoming experiments will encapsulate scaling, PCA, and classification inside `sklearn.pipeline.Pipeline` objects to guarantee leak-free cross-validation.
3. **Fixed Cross-Validation Folds:**
   - The same `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` split will be reused across all models, ensuring that an all-features baseline and dimensionality-reduced models are compared on identical data partitions.

---

## 7. Next Steps

The dataset is now structured, verified, and ready for:
- Implementing an all-features baseline classification benchmark.
- Experimentally comparing unscaled versus standardized inputs.
- Investigating whether dimensionality reduction (e.g. PCA) preserves disease-class discrimination while reducing computational complexity.

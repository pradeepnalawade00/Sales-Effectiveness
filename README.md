# PRCL-0019: Sales Effectiveness — Lead Category Prediction Using Machine Learning

## Project Overview
FicZon Inc. is an IT solutions provider offering on-premises and SaaS-based products whose leads are primarily generated through digital channels. Currently, lead quality is categorized manually by sales staff and used mainly for post-hoc analysis rather than real-time prioritization.

This project builds a **leakage-safe Machine Learning classification pipeline** to pre-categorize incoming leads as **High Potential** or **Low Potential** at capture time, enabling sales teams to prioritize high-converting opportunities.

---

## Dataset & Database Connection
- **Source:** MySQL (`project_sales.data`)
- **Size:** 7,422 raw records (7,420 after deduplication), 9 raw columns
- **Target (`Lead_Category`):** Derived from `Status` using exact case-sensitive mapping:
  - **High Potential (38.4%, n = 2,849):** `CONVERTED`, `converted`, `In Progress Positive`, `Potential`, `Long Term`
  - **Low Potential (61.6%, n = 4,571):** `In Progress Negative`, `Not Responding`, `Just Enquiry`, `Junk Lead`, `LOST`, `Open`

> **Security Note:** Database credentials are never hard-coded in the notebook. Create a local `.env` file with `DB_PASSWORD=<password>` (excluded via `.gitignore`) or enter it interactively at the `getpass()` prompt.

---

## Methodology & Key Engineering Practices
1. **Data Audit & Cleaning:** Standardized blank/whitespace strings (`r'^\s*$'`) to `NaN` (uncovering 1,810 missing `Mobile` values and 98 missing categorical entries) and parsed `Created` timestamps with `dayfirst=True` (Apr–Nov 2018).
2. **Leakage-Safe Pipelines:** Encapsulated `SimpleImputer(strategy='median')`, `StandardScaler()`, and `OneHotEncoder(handle_unknown='ignore', drop='first')` inside `ColumnTransformer` + `Pipeline` fitted strictly within training/CV folds.
3. **Model Selection & Validation:** Evaluated 6 classifier families using 5-fold Stratified `GridSearchCV` optimizing `f1_macro`, verified stability with Repeated Stratified CV (`5×3`), computed 95% bootstrap confidence intervals (1,000 resamples), and checked probability calibration (`CalibratedClassifierCV`, Brier Score, Log Loss).
4. **Out-of-Fold Interpretability:** Computed 5-fold CV Permutation Importance on `X_train` without reusing the held-out test set.

---

## Model Comparison Results (5-Fold Stratified CV & Held-Out Test Set, n = 1,484)

| Model (Tuned) | CV Macro F1 (Mean ± Std) | Test Accuracy | Test Macro F1 | Best Hyperparameters |
| :--- | :---: | :---: | :---: | :--- |
| **Gradient Boosting (Selected)** | **0.6994 ± 0.0152** | **0.7473** | **0.7201** | `learning_rate=0.1, max_depth=3, n_estimators=100` |
| Random Forest | 0.6888 ± 0.0200 | 0.7129 | 0.7079 | `max_depth=14, min_samples_leaf=5, n_estimators=150` |
| Logistic Regression | 0.6867 ± 0.0161 | 0.7089 | 0.7007 | `C=1.0` |
| SVM (RBF) | 0.6799 ± 0.0202 | 0.7096 | 0.7026 | `C=1.0, kernel='rbf'` |
| KNN | 0.6665 ± 0.0121 | 0.7035 | 0.6732 | `n_neighbors=15, weights='uniform'` |
| Decision Tree | 0.6612 ± 0.0182 | 0.6678 | 0.6654 | `max_depth=8, min_samples_leaf=30` |

### Selected Model Summary: Gradient Boosting (Tuned)
- **Best Hyperparameters:** `learning_rate=0.1`, `max_depth=3`, `n_estimators=100`
- **Repeated CV (5×3):** Accuracy `0.7257 ± 0.0119` | Macro F1 `0.6968 ± 0.0122`
- **Held-Out Test Accuracy:** `74.73%` (95% CI: `[72.30%, 76.89%]`)
- **Held-Out Macro F1:** `0.7201` (95% CI: `[0.6952, 0.7438]`)
- **Probability Calibration:** Brier Score `0.1667` → `0.1664` (sigmoid-calibrated) | Log Loss `0.4986` → `0.4965`
- **Top Features (CV Permutation Importance):** `Location` (`0.0793`), `Product_ID` (`0.0467`), `Sales_Agent` (`0.0350`), `Source` (`0.0229`)

---

## Repository Structure
- `PRCL_0019_Sales_Effectiveness_CORRECTED (1).ipynb` — Complete end-to-end Jupyter Notebook with all executed outputs
- `OUTPUTS.md` — Visual gallery of all 13 generated EDA, diagnostic, evaluation, and interpretability charts
- `outputs/` — Exported PNG figures referenced in `OUTPUTS.md`
- `.gitignore` — Excludes `.env`, checkpoints, and cache files

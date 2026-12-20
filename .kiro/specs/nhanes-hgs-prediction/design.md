# Design Document

## Overview
The pipeline processes NHANES 2011–2014 tabular datasets to predict low relative handgrip strength (`low_hgs_bmi`) from demographic covariates and chronic prescription medication usage. It compares a linear baseline (Logistic Regression) with a tree-based gradient boosting model (XGBoost) capable of capturing non-linear drug-drug interactions, followed by SHAP interaction analysis.

## Architecture
```text
├── data/
│   └── nhanes_40plus_clean.csv  # Cleaned analytical cohort (N ≈ 6,421, gitignored)
├── figures/                     # Saved EDA, ROC/PR curves, and SHAP plots
├── results/                     # Metrics summary tables (CSV/JSON)
├── prepare_data.py              # NHANES loading, SEQN merging, FNIH target, Multum drug mapping (completed)
├── initial_eda.py               # Exploratory data analysis script (completed)
├── src/
│   ├── train_eval.py            # 80/20 split, preprocessing pipelines, LogReg & XGBoost training/eval
│   └── explain.py               # SHAP summary and drug-drug interaction plots
├── tests/
│   └── test_pipeline.py         # Pytest suite for leakage, FNIH logic, and data bounds
├── requirements.txt
└── README.md
```

## Components and Interfaces

## Data Flow & Processing Components

### 1. Data Preparation (`prepare_data.py` — Completed)

**Inputs:** NHANES `.xpt` files (`DEMO_G/H`, `BMX_G/H`, `MGX_G/H`, `RXQ_RX_G/H`, `RXQ_DRUG`).

**Drug Classification (`RXQ_DRUG`):**  
Multum Lexicon category columns (`RXDDCN1`–`RXDDCNn`) are concatenated, lowercased, and matched against these keyword patterns:

| Feature | Keywords |
|---|---|
| `is_statin` | `statins` |
| `is_corticosteroid` | `glucocorticoids\|adrenal cortical steroids` |
| `is_antihypertensive` | `antihypertensive\|ace inhibitors\|angiotensin\|beta-adrenergic\|calcium channel\|diuretics` |
| `is_antidiabetic` | `antidiabetic\|insulin` |

**Per-participant Aggregation (`RXQ_RX`):**  
Each participant's medication records are merged with the drug map on `RXDDRGID`, then grouped by `SEQN` using `max` aggregation — so a participant receives `is_statin = 1` if any of their prescriptions maps to that class. `total_meds` is the `max` of `RXDCOUNT` (total distinct medications reported).

**HGS Computation:**  
Maximum handgrip strength across all six dynamometer trials (three per hand) is computed as:
```
MAX_HGS_ONE_HAND = max(MGXH1T1, MGXH1T2, MGXH1T3, MGXH2T1, MGXH2T2, MGXH2T3)
```
This is the strongest single reading across both hands, not an average.

**Merging:** Joins `DEMO`, `BMX` (via `BMXBMI`), `MGX` (via `MAX_HGS_ONE_HAND`), and aggregated medication features onto `SEQN` using inner joins. Both NHANES cycles (G: 2011–2012, H: 2013–2014) are concatenated, with a `cycle` column indicating the source cycle.

**Cohort Filter:** Keeps adults aged 40+ (`RIDAGEYR >= 40`) with non-missing `BMXBMI` and non-missing `MAX_HGS_ONE_HAND`.

**Target (`low_hgs_bmi`):**
```
HGS_BMI = MAX_HGS_ONE_HAND / BMXBMI

low_hgs_bmi = 1  if (RIAGENDR == 1) and (HGS_BMI < 1.00)   # Men
              1  if (RIAGENDR == 2) and (HGS_BMI < 0.56)   # Women
              0  otherwise
```

**Output CSV schema (`data/nhanes_40plus_clean.csv`):**

| Column | Description |
|---|---|
| `SEQN` | Unique participant identifier |
| `RIDAGEYR` | Age in years |
| `RIAGENDR` | Sex (1 = Male, 2 = Female) |
| `RIDRETH3` | Race/ethnicity code |
| `BMXBMI` | Body mass index (kg/m²) |
| `MAX_HGS_ONE_HAND` | Maximum HGS across all 6 trials (kg) |
| `is_statin` | Binary: participant has a statin prescription |
| `is_corticosteroid` | Binary: participant has a corticosteroid prescription |
| `is_antihypertensive` | Binary: participant has an antihypertensive prescription |
| `is_antidiabetic` | Binary: participant has an antidiabetic prescription |
| `total_meds` | Total distinct medications reported (`RXDCOUNT`) |
| `HGS_BMI` | Relative handgrip strength ratio |
| `low_hgs_bmi` | Binary target (FNIH criteria) |
| `cycle` | NHANES cycle (`G` or `H`) |

## Data Models

The analytical cohort is a flat tabular structure with one row per NHANES participant. The schema is defined by the output of `prepare_data.py` and consumed unchanged by all downstream scripts.

**Cohort row (`nhanes_40plus_clean.csv`):**

| Field | Type | Source |
|---|---|---|
| `SEQN` | int | NHANES participant ID |
| `RIDAGEYR` | float | Age in years |
| `RIAGENDR` | int | Sex (1 = Male, 2 = Female) |
| `RIDRETH3` | int | Race/ethnicity code |
| `BMXBMI` | float | BMI (kg/m²) |
| `MAX_HGS_ONE_HAND` | float | Max HGS across 6 trials (kg) |
| `is_statin` | int (0/1) | Statin prescription flag |
| `is_corticosteroid` | int (0/1) | Corticosteroid flag |
| `is_antihypertensive` | int (0/1) | Antihypertensive flag |
| `is_antidiabetic` | int (0/1) | Antidiabetic flag |
| `total_meds` | float | Total distinct medications (`RXDCOUNT`) |
| `HGS_BMI` | float | `MAX_HGS_ONE_HAND / BMXBMI` |
| `low_hgs_bmi` | int (0/1) | FNIH binary target |
| `cycle` | str | NHANES cycle (`G` or `H`) |

There are no nested or relational data structures; model artifacts (fitted `Pipeline` objects) are serialized to disk as needed but are not part of the analytical data model.

### 2. Modeling & Evaluation (`src/train_eval.py`)

**Input:** Loads `data/nhanes_40plus_clean.csv`.

**Features (`X`):**
* Continuous: `RIDAGEYR`, `total_meds`
* Categorical: `RIAGENDR`, `RIDRETH3`
* Binary medication indicators: `is_statin`, `is_antihypertensive`, `is_antidiabetic`, `is_corticosteroid`

**Target (`y`):** `low_hgs_bmi`

**Split:** `train_test_split(..., test_size=0.20, stratify=y, random_state=42)` ensuring disjoint `SEQN` sets across training and test partitions.

**Preprocessing (`ColumnTransformer`):**
* `StandardScaler` on continuous features (`RIDAGEYR`, `total_meds`).
* `OneHotEncoder(drop='first', handle_unknown='ignore')` on categorical features (`RIAGENDR`, `RIDRETH3`).
* Passthrough on binary medication indicators (`is_statin`, `is_antihypertensive`, `is_antidiabetic`, `is_corticosteroid`).

All transformers are fit exclusively on the training set inside a `scikit-learn` `Pipeline` to prevent leakage.

**Models:**
1. **Baseline:** `LogisticRegression(max_iter=1000, random_state=42)`
2. **Primary:** `XGBClassifier(eval_metric='logloss', random_state=42)`, with a sensitivity check using `scale_pos_weight` computed strictly on the training set to account for the ~7% positive class prevalence.

**Evaluation Metrics:** `roc_auc_score` (AUROC) and `average_precision_score` (AUPRC) on the held-out test set, with 1,000-iteration bootstrap 95% confidence intervals, saved to `results/model_comparison.csv`.

### 3. Explainability (`src/explain.py`)

Uses `shap.TreeExplainer` on the trained XGBoost model evaluated on the transformed test features. Computes:
* Main SHAP values (`shap_values`) — per-feature contribution to predictions.
* Pairwise SHAP interaction values (`shap_interaction_values`) — to isolate synergistic effects between chronic medication classes (e.g., `is_statin × is_antidiabetic`).

Visualizations (summary plot, interaction heatmap) are saved to `figures/`.

### 4. Verification & Testing (`tests/test_pipeline.py`)

Uses `pytest` to assert:
* `set(train_df['SEQN']).isdisjoint(set(test_df['SEQN']))` — no participant appears in both splits.
* `(cohort_df['RIDAGEYR'] >= 40).all()` — cohort age bound.
* Exact boundary behavior of the FNIH threshold logic: `HGS_BMI = 0.99` → `low_hgs_bmi = 1` for men; `HGS_BMI = 1.00` → `low_hgs_bmi = 0` for men; `HGS_BMI = 0.55` → `low_hgs_bmi = 1` for women; `HGS_BMI = 0.56` → `low_hgs_bmi = 0` for women.
* Physiological ranges: `10 <= BMXBMI <= 100`, `40 <= RIDAGEYR <= 120`, `0 < MAX_HGS_ONE_HAND <= 150`.

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: FNIH threshold monotonicity

*For any* participant record, increasing `MAX_HGS_ONE_HAND` while holding `BMXBMI` and `RIAGENDR` fixed shall never cause `low_hgs_bmi` to change from `0` to `1`.

**Validates: Requirements 2.2**

### Property 2: Medication flag aggregation correctness

*For any* participant with at least one prescription belonging to a drug class, the corresponding binary flag (`is_statin`, `is_antihypertensive`, `is_antidiabetic`, `is_corticosteroid`) shall equal `1`; for a participant with no prescriptions in that class the flag shall equal `0`.

**Validates: Requirements 3.1**

### Property 3: Train/test SEQN disjointness

*For any* random seed passed to the splitter, the set of `SEQN` values in the training partition and the set in the test partition shall be disjoint.

**Validates: Requirements 4.2**

### Property 4: Preprocessing fit-on-train-only

*For any* valid cohort, fitting the `ColumnTransformer` on the training set and transforming both train and test sets inside a single `Pipeline` shall produce test-set statistics that differ from those derived by fitting on the full cohort, confirming that no test-set information leaks into the scaler or encoder parameters.

**Validates: Requirements 4.3**

## Error Handling

* Missing `BMXBMI` or `MAX_HGS_ONE_HAND` values cause the participant to be dropped at the cohort filter step (inner join + `notna()` check); no imputation is performed.
* Drugs absent from `RXQ_DRUG` after the left-join receive `NaN` medication flags, which are filled to `0` before aggregation.
* `handle_unknown='ignore'` on `OneHotEncoder` silently zero-codes unseen categories at inference time.

## Testing Strategy

**Dual testing approach:**

* **Unit / property tests** (`tests/test_pipeline.py`, `pytest`): verify FNIH boundary logic, cohort age bounds, disjoint splits, and physiological feature ranges using concrete examples and parameterized boundary cases.
* **Integration tests**: end-to-end execution of `prepare_data.py` on the real `.xpt` files; verify that the output CSV row count is non-zero, all required columns are present, and `low_hgs_bmi` prevalence is in an expected clinical range (~5–15%).

Property-based testing is not the primary strategy here because the core logic consists of threshold comparisons and `max` aggregations over fixed NHANES inputs rather than a large space of structurally varied inputs. The boundary cases in Requirement 2 are best covered by parameterized example tests at the exact cutoff values (`0.99 / 1.00` for men, `0.55 / 0.56` for women).

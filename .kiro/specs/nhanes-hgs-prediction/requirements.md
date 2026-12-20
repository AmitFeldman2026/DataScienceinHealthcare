# Requirements Document

## Introduction
This project investigates whether non-linear interactions among four common chronic medication classes (Statins, Antihypertensives, Antidiabetics, and Corticosteroids) improve the prediction of clinically low relative handgrip strength (`HGS/BMI`) in adults aged 40 and older, using data from the National Health and Nutrition Examination Survey (NHANES) 2011–2014 cycles.

## Requirements

### Requirement 1: Analytical Cohort Construction
**User Story:** As a data scientist, I want to construct a clean, reproducible cohort of adults aged 40+ with complete handgrip strength, BMI, and prescription medication data, so that the analysis is free of missing target values or invalid NHANES sentinel codes.

#### Acceptance Criteria
1. WHEN raw NHANES 2011–2014 files (`DEMO`, `BMX`, `MGX`, `RXQ_RX`, `RXQ_DRUG`) are merged THEN the system SHALL join records strictly on the unique participant identifier (`SEQN`).
2. WHEN filtering participants THEN the system SHALL retain only adults aged 40 years or older (`RIDAGEYR >= 40`) with valid, non-missing maximum handgrip strength, BMI, and prescription medication status (yielding `N = 6,421`).
3. WHEN cleaning numeric features THEN the system SHALL replace NHANES refusal/don't-know sentinel codes (e.g., `7777`, `9999`) with `NaN` prior to filtering.

### Requirement 2: Clinical Outcome Definition (FNIH Criteria)
**User Story:** As a clinical researcher, I want to define low relative handgrip strength using established FNIH clinical cutoffs, so that the target variable reflects clinically meaningful muscle weakness.

#### Acceptance Criteria
1. WHEN calculating relative handgrip strength THEN the system SHALL compute `HGS_BMI = max_handgrip_strength / BMI`.
2. WHEN assigning the binary target `low_hgs_bmi` THEN the system SHALL assign `1` if `sex == Male` and `HGS_BMI < 1.00`, OR if `sex == Female` and `HGS_BMI < 0.56`; otherwise, it SHALL assign `0`.

### Requirement 3: Chronic Medication Feature Engineering
**User Story:** As a researcher, I want to accurately classify prescription drugs into four target chronic therapeutic classes and compute total medication burden, so that the models can evaluate both individual and combined drug effects.

#### Acceptance Criteria
1. WHEN mapping prescription medications THEN the system SHALL use Multum Lexicon therapeutic category codes (`RXQ_DRUG`) to generate four binary indicator features (`has_statin`, `has_antihypertensive`, `has_antidiabetic`, `has_corticosteroid`).
2. WHEN computing polypharmacy burden THEN the system SHALL calculate `total_med_count` representing the total number of distinct prescription medications reported by the participant.

### Requirement 4: Data Splitting & Leakage Prevention
**User Story:** As a machine learning practitioner, I want to split the dataset into stratified training and testing sets before any preprocessing or scaling, so that data leakage is strictly prevented.

#### Acceptance Criteria
1. WHEN splitting the cohort THEN the system SHALL perform a stratified 80/20 train-test split based on `low_hgs_bmi` with a fixed random seed (`random_state=42`).
2. WHEN verifying split integrity THEN the sets of `SEQN` identifiers in the training set and test set SHALL be strictly disjoint.
3. WHEN fitting scalers or encoders THEN all transformations SHALL be fit exclusively on the training set inside a `scikit-learn` pipeline.

### Requirement 5: Predictive Modeling & Evaluation
**User Story:** As a researcher, I want to compare an XGBoost classifier against a baseline Logistic Regression model on identical features, so that I can test whether non-linear drug-drug interactions improve predictive performance.

#### Acceptance Criteria
1. WHEN training the baseline model THEN the system SHALL fit a Logistic Regression classifier using demographics (`age`, `sex`, `race_ethnicity`), the four binary medication indicators, and `total_med_count`.
2. WHEN training the primary model THEN the system SHALL fit an XGBoost classifier on the exact same feature set.
3. WHEN evaluating both models on the held-out test set THEN the system SHALL compute and report `AUROC` and `AUPRC` (with 95% bootstrap confidence intervals).

### Requirement 6: Model Explainability & Pipeline Testing
**User Story:** As a researcher, I want to interpret drug-drug interactions using SHAP values and verify pipeline correctness using automated unit tests, so that the findings are clinically interpretable and bug-free.

#### Acceptance Criteria
1. WHEN explaining the XGBoost model THEN the system SHALL compute SHAP values and SHAP interaction values for the four chronic medication classes and save summary plots.
2. WHEN running the test suite via `pytest` THEN automated tests SHALL verify cohort age bounds, FNIH threshold logic, disjoint `SEQN` splits, and physiological feature ranges.

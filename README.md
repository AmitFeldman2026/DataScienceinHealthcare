Predicting Low Relative Handgrip Strength from Chronic Medication Interactions in NHANES

**Team Members:** Amit Feldman, Steven Tepper, Anastasia Monogrov

1\. Dataset

**Source:** National Health and Nutrition Examination Survey (NHANES), 2011-2014 cycles (files downloaded: DEMO, BMX, MGX, RXQ_RX, RXQ_DRUG).

- **Analytical Sample Size:** N = 6,421 adults aged 40+ with complete handgrip strength, BMI, and prescription medication records.
- **Key Variables:**
  - **Outcome:** Low relative handgrip strength (HGS/BMI), defined using the foundation for the National Institutes of Health (FNIH) clinical cutoffs (< 1.00 for men and < 0.56 for women). Overall prevalence in our cohort is 7.2% (462 cases). {We need to verify if we need to stratify by age.}
  - **Predictors:** Four chronic medication classes classified via Multum Lexicon therapeutic codes (Statins, Antihypertensives, Antidiabetics, Corticosteroids), total medication count, and demographic covariates (age, sex, race/ethnicity)

2\. Research Question

"In the NHANES 2011-2014 dataset, does an XGBoost model capturing interactions among four common chronic medication classes, predict low relative handgrip strength (HGS/BMI) in adults aged 40+ with a higher AUROC than a baseline logistic regression model, using demographics, individual medications, and total medication count?"

3\. Literature & Research Gap

| **Field**      | **Paper 1 (Same Data & Outcome Definition)**                                                                                                                   | **Paper 2 (Same Research Domain)**                                                                                                                                  |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Title**      | Comparison of grip strength measurements for predicting all-cause mortality among adults aged 20+ years from the NHANES 2011-2014 (_Scientific Reports_, 2024) | Association Between Reduced Handgrip Strength and Commonly Prescribed Medications (_medRxiv_, 2020)                                                                 |
| **Question**   | Which grip strength measure (raw HGS, HGS/BMI, etc.) best predicts all-cause mortality in US adults?                                                           | Are polypharmacy and common chronic medications linked to lower handgrip strength in adults?                                                                        |
| **Data**       | NHANES 2011-2014 (9,583 adults aged 20 or older)                                                                                                               | NHANES 2011-2012 only (4,566 adults aged 30 years or older)                                                                                                         |
| **Method**     | Survival analysis (Cox models) comparing 5 continuous grip strength ratios (including HGS/BMI) and 3 low-strength cutoffs (including FNIH criteria)            | Multivariable linear regression adjusted for age, sex, height, arm size, and BMI, testing medication count and individual drug classes                              |
| **Validation** | Internal survival follow-up using linked national mortality records (NDI)                                                                                      | Cross-sectional analysis on the same 2011-2012 sample (no train/test split)                                                                                         |
| **Result**     | Low grip strength strongly predicts mortality (HR = 2.20 in men, 2.52 in women; max AUC = 0.714), and HGS/BMI works well to identify high-risk patients        | Taking more medications lowers grip strength (p < 0.001); statins, blood pressure drugs (ACEi, ARBs, CCBs, diuretics), and sulfonylureas were linked to weaker grip |
| **Left Open**  | Looks at mortality risk, not which medications or drug combinations associated with low HGS/BMI                                                                | Used only 2011-2012 data, tested each drug class separately with linear models, and did not check drug-drug interactions or clinical low HGS/BMI cutoffs            |

**Research Gap:** Previous studies tested chronic medications one by one using linear models on raw grip strength. They did not test whether non-linear interactions between multiple co-prescribed drugs better predict clinically low relative grip strength (HGS/BMI).

4\. Approach

- **Methods:** Train an XGBoost classifier on demographics (age, sex, race/ethnicity), binary chronic medication indicators, and total medication count to capture non-linear drug-drug interactions, using SHAP values to interpret key combinations.
- **Baseline:** Logistic Regression trained on the same demographic features, individual binary medication indicators, and total chronic medication count.
- **Validation:** Stratified 80/20 train-test split by participant ID (SEQN) prior to preprocessing to prevent data leakage. Model performance will be evaluated on the held-out test set using AUROCand AUPRC.

5\. Timeline (Weekly Milestones)

- **Week 7 (2 Dec):** Complete data cleaning, verify medication grouping, and explore drug combinations in the dataset.
- **Week 8 (9 Dec):** Split the data into train/test sets and build the baseline Logistic Regression model.
- **Week 9 (16 Dec):** Train the XGBoost model and compare AUROC/AUPRC scores against the baseline.
- **Week 10 (23 Dec):** Run SHAP to check key drug interactions and test that the code works properly.
- **Week 11 (30 Dec):** Organize the GitHub files, write a short results summary, and submit the project.



# נספח: טבלת הסיכום של בדיקת הנתונים


| Group | N | Age (Mean ± SD) | BMI (Mean ± SD) | HGS/BMI (Mean ± SD) | Low HGS/BMI (%) | Statins (%) | Antihypertensives (%) | Antidiabetics (%) | Corticosteroids (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Total Sample (40+)** | 6,421 | 59.1 ± 12.0 | 29.3 ± 6.9 | 1.24 ± 0.45 | 7.2% (462) | 27.8% | 44.8% | 16.4% | 2.2% |
| **Men** | 3,129 | 59.2 ± 12.0 | 28.7 ± 5.8 | 1.54 ± 0.39 | 8.0% (251) | 29.6% | 43.6% | 17.3% | 1.9% |
| **Women** | 3,292 | 59.0 ± 12.1 | 30.0 ± 7.6 | 0.96 ± 0.29 | 6.4% (211) | 26.0% | 46.0% | 15.6% | 2.5% |

![Initial EDA Summary](figures/initial_eda_summary.png)

**ממצאים ראשוניים (EDA):**
מדגם המחקר הסופי שלנו כולל **6,421 נבדקים בני 40 ומעלה** מתוך מחזורי NHANES 2011–2014, כאשר **7.2% מהם (462 נבדקים)** עומדים בהגדרה הקלינית של FNIH לכוח אחיזת יד יחסי נמוך (`HGS/BMI < 1.00` לגברים ו-`< 0.56` לנשים). כפי שניתן לראות בגרף, שכיחות חולשת השרירים עולה בחדות ככל שמספר קבוצות התרופות הכרוניות הנלקחות במקביל גדל — מ-**2.8%** בקרב נבדקים שאינם נוטלים אף אחת מהתרופות הללו, ל-**6.5%** (תרופה אחת), **13.3%** (2 תרופות), ועד **18.8%** בקרב מי שנוטלים 3 קבוצות תרופות או יותר. מגמת עלייה חדה זו מחזקת את הצורך לבדוק האם אינטראקציות לא-ליניאריות בין סוגי תרופות ספציפיים (באמצעות מודל XGBoost) משפרות את יכולת הניבוי מעבר לספירת תרופות פשוטה ולמודלים ליניאריים.

**Initial Exploratory Findings:**
Our final analytical cohort includes **6,421 adults aged 40+** from the NHANES 2011–2014 cycles, with an overall prevalence of **7.2% (462 cases)** meeting the FNIH clinical criteria for low relative handgrip strength (`HGS/BMI < 1.00` for men and `< 0.56` for women). As shown in the figure above, the prevalence of low `HGS/BMI` increases sharply with concurrent use of our target chronic medication classes—rising from **2.8%** among individuals taking none of these medications to **6.5%** (1 class), **13.3%** (2 classes), and **18.8%** (3+ classes). This steep upward trend provides strong preliminary motivation to investigate whether non-linear interactions between specific drug classes (modeled via XGBoost) improve risk prediction beyond simple medication counts and linear models.




---

## 6. Final Model Results

### Overall Performance (Held-out Test Set, N = 1,285)

| Model | AUROC | 95% CI | AUPRC | 95% CI |
|---|---|---|---|---|
| Logistic Regression | 0.779 | [0.734, 0.821] | 0.208 | [0.151, 0.295] |
| XGBoost (default) | 0.655 | [0.599, 0.712] | 0.131 | [0.094, 0.194] |
| XGBoost (regularized) | 0.774 | [0.725, 0.817] | 0.205 | [0.147, 0.289] |

Bootstrap 95% CIs from 1,000 resamples (percentile method). Positive class prevalence: 7.2% (93/1,285 test-set participants).

**Key finding:** Default XGBoost severely underperformed (AUROC 0.655), indicating overfitting with unrestricted tree depth. After regularization (`max_depth=3, learning_rate=0.05, n_estimators=100, subsample=0.8`), XGBoost recovered to AUROC 0.774 -- matching Logistic Regression within confidence interval overlap. The near-identical performance of the linear and regularized non-linear models suggests that the relationship between chronic medications, demographics, and low HGS/BMI is predominantly additive, with no detectable non-linear interaction gain in this feature set.

### Age Subgroup Performance (Regularized XGBoost vs. Logistic Regression)

| Age Group | N | Prevalence | LogReg AUROC | LogReg AUPRC | XGBoost AUROC | XGBoost AUPRC |
|---|---|---|---|---|---|---|
| 40-64 | 852 | 4.2% | 0.790 | 0.155 | 0.784 | 0.169 |
| 65+ | 433 | 12.9% | 0.670 | 0.241 | 0.657 | 0.230 |

Both models perform better in the 40-64 group despite higher outcome prevalence in the older group. This likely reflects greater phenotypic heterogeneity in grip strength among older adults, where unmeasured factors (muscle disease, comorbidity severity, functional decline) drive low HGS/BMI beyond the medication and demographic predictors available here.

---

## 7. SHAP Interaction Findings

SHAP values were computed using `shap.TreeExplainer` on the regularized XGBoost model evaluated on the held-out test set.

### Mean Absolute SHAP Values -- Medication Features

| Feature | Mean |SHAP| |
|---|---|
| Antidiabetic Meds | 0.131 |
| Antihypertensive Meds | 0.043 |
| Statins | 0.024 |
| Corticosteroids | 0.020 |

Antidiabetic medications carry the largest individual contribution to predicted low HGS/BMI -- roughly three times that of antihypertensives -- consistent with the well-established link between diabetes and sarcopenia.

### Drug-Drug Interaction Strength

**Strongest pairwise interaction:** Antihypertensive Meds x Antidiabetic Meds (mean |SHAP interaction| = 0.00333).

All off-diagonal interaction values were small relative to main effects, confirming the additive interpretation: **co-prescription of multiple chronic drug classes does not synergistically amplify low HGS/BMI risk beyond the sum of their individual contributions** in this cohort. The regularized XGBoost model found no meaningful non-linear drug interaction signal that a logistic regression model missed.

Figures:
- `figures/shap_summary.png` -- SHAP beeswarm summary for all features (clean English labels)
- `figures/shap_interactions.png` -- 4x4 mean absolute SHAP interaction heatmap for the four medication classes

---

## 8. How to Run

### Prerequisites

```
pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn pytest
```

Data files (NHANES `.xpt` files) are gitignored. Place them in `data/` and run `prepare_data.py` once to generate `data/nhanes_40plus_clean.csv`.

### Scripts

| Script | Purpose |
|---|---|
| `python prepare_data.py` | Load NHANES files, merge on SEQN, compute FNIH target, save `data/nhanes_40plus_clean.csv` |
| `python src/train_eval.py` | Stratified split, train all three models, print AUROC/AUPRC with 95% CIs and age subgroup results, save `results/model_comparison.csv` |
| `python src/explain.py` | Train regularized XGBoost, compute SHAP values and interaction values, save figures |
| `pytest tests/test_pipeline.py -v` | Run 30 unit tests covering data leakage, cohort bounds, FNIH cutoffs, and physiological ranges |

### Test Suite (pytest)

```bash
pytest tests/test_pipeline.py -v
```

The suite covers:

- **SEQN disjointness** -- train and test sets share no participant IDs (verified across 3 random seeds)
- **Cohort age bounds** -- all participants are aged 40 or older
- **Feature completeness** -- no missing values in any model feature or target column
- **FNIH boundary logic** -- exact cutoff behavior at `HGS/BMI = 0.99/1.00` (men) and `0.55/0.56` (women); monotonicity property
- **Physiological ranges** -- BMI (10-100), age (40-120), HGS (0-150), binary indicators in {0, 1}

All 30 tests pass on `data/nhanes_40plus_clean.csv`.

---

## 9. AI Usage Transparency Statement

This project used **Kiro** (Amazon's spec-driven AI development assistant) to accelerate implementation across all pipeline phases. Below is a precise account of AI involvement.

### Spec-Driven Development

Kiro was used to draft and iteratively refine three specification documents -- `requirements.md`, `design.md`, and `tasks.md` -- in `.kiro/specs/nhanes-hgs-prediction/`. These specs encode the research design decisions (FNIH criteria, feature set, train/test split strategy, evaluation metrics) as formal requirements and architectural blueprints that guided all subsequent code generation.

### Pipeline Implementation (`prepare_data.py`, `src/train_eval.py`)

Kiro generated the initial implementation of both scripts from the spec. The NHANES data loading, Multum Lexicon drug classification regex patterns, FNIH target logic, `ColumnTransformer` preprocessing pipeline, bootstrap CI computation, and three-model evaluation loop were all implemented via AI-generated code, then reviewed and debugged by the team (e.g., correcting the `MAX_HGS_ONE_HAND` computation from an average to a true maximum across all 6 trials, fixing column name mismatches between the spec and the actual CSV schema).

### SHAP Analysis (`src/explain.py`)

Kiro implemented the SHAP explainability script: `TreeExplainer` setup, SHAP interaction value extraction, medication feature index detection via `get_feature_names_out()`, and both figure generation routines (beeswarm summary, 4x4 interaction heatmap). The clean English feature name mapping (replacing transformer prefixes with publication-ready labels) was also applied via AI-assisted editing.

### Automated Testing (`tests/test_pipeline.py`)

Kiro generated the full pytest suite (30 tests) from the design spec's correctness properties and testing strategy section, including the parametrized FNIH boundary tests, module-scoped CSV fixture, and monotonicity property test.

### Human Oversight

All AI-generated code was reviewed by the team before execution. Research design decisions (choice of FNIH cutoffs, feature set, drug classification keywords, model hyperparameters) were made by the team and encoded in the spec; Kiro translated them into code. Final interpretation of results and clinical conclusions are the team's own.

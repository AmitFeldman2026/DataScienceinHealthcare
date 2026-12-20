# Implementation Plan

- [x] 1. Set up project repository structure, `.gitignore` (excluding `data/`), and `README.md` with approved project proposal and EDA summary.
- [x] 2. Implement NHANES 2011–2014 data loading, merging on `SEQN`, Multum Lexicon medication mapping, and FNIH `low_hgs_bmi` target creation (`src/data_prep.py`).
- [x] 3. Generate initial exploratory data analysis (EDA) summary table and multi-medication prevalence chart (`figures/initial_eda_summary.png`).
- [x] 4. Implement stratified 80/20 train-test split by `SEQN` and `scikit-learn` preprocessing pipeline (`src/train_eval.py`).
- [x] 5. Train and evaluate baseline Logistic Regression model on the test set (AUROC, AUPRC, and 95% bootstrap CIs).
- [x] 6. Train and evaluate XGBoost classifier on the identical feature set and compare metrics against the baseline (`results/model_comparison.csv`).
- [x] 7. Implement SHAP value and SHAP interaction value analysis for the XGBoost model and export figures (`src/explain.py`).
- [x] 8. Write and execute `pytest` unit tests covering data leakage, cohort age bounds, FNIH cutoff logic, and feature value ranges (`tests/test_pipeline.py`).
- [x] 9. Update `README.md` with final test results, SHAP interaction findings, subgroup checks, and AI usage transparency statement.

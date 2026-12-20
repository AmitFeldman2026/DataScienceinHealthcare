# -*- coding: utf-8 -*-
"""
train_eval.py
=============
Stratified train/test split, preprocessing pipeline, Logistic Regression
baseline, and XGBoost classifier with AUROC/AUPRC evaluation and 95%
bootstrap confidence intervals.

Run from project root:
    python src/train_eval.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Paths (resolved relative to this file's location, so the script works
# regardless of which directory it is launched from)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "nhanes_40plus_clean.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)

FEATURE_COLS = [
    "RIDAGEYR",           # continuous
    "total_meds",         # continuous
    "RIAGENDR",           # categorical
    "RIDRETH3",           # categorical
    "is_statin",          # binary
    "is_antihypertensive",
    "is_antidiabetic",
    "is_corticosteroid",
]
TARGET_COL = "low_hgs_bmi"

X = df[FEATURE_COLS]
y = df[TARGET_COL]

# ---------------------------------------------------------------------------
# 2. Stratified 80/20 split
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# Verify SEQN disjointness using the original dataframe index as a proxy.
# The split is performed on X (which inherits df's index = row position),
# so train and test index sets must be disjoint.
train_idx = set(X_train.index)
test_idx = set(X_test.index)
assert train_idx.isdisjoint(test_idx), (
    "Data leakage detected: overlapping row indices between train and test sets."
)

# Also verify using SEQN if present
if "SEQN" in df.columns:
    train_seqn = set(df.loc[X_train.index, "SEQN"])
    test_seqn = set(df.loc[X_test.index, "SEQN"])
    assert train_seqn.isdisjoint(test_seqn), (
        "Data leakage detected: overlapping SEQN values between train and test sets."
    )
    print(f"SEQN disjointness verified: {len(train_seqn)} train / {len(test_seqn)} test participants, 0 overlap.")
else:
    print("SEQN column not in feature set — index disjointness verified instead.")

print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")
print(f"Positive class prevalence — train: {y_train.mean():.1%} | test: {y_test.mean():.1%}")

# ---------------------------------------------------------------------------
# 3. Preprocessing pipeline
# ---------------------------------------------------------------------------
continuous_features = ["RIDAGEYR", "total_meds"]
categorical_features = ["RIAGENDR", "RIDRETH3"]
binary_features = ["is_statin", "is_antihypertensive", "is_antidiabetic", "is_corticosteroid"]

preprocessor = ColumnTransformer(
    transformers=[
        ("scale", StandardScaler(), continuous_features),
        ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_features),
        ("passthrough", "passthrough", binary_features),
    ],
    remainder="drop",
)

# ---------------------------------------------------------------------------
# 4. Models
# ---------------------------------------------------------------------------
logreg_pipe = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
])

# scale_pos_weight computed strictly from the training set
neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
spw = neg_count / pos_count

xgb_pipe = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        eval_metric="logloss",
        random_state=42,
        scale_pos_weight=spw,
    )),
])

xgb_reg_pipe = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        max_depth=3,
        learning_rate=0.05,
        n_estimators=100,
        subsample=0.8,
        eval_metric="logloss",
        random_state=42,
        scale_pos_weight=spw,
    )),
])

# ---------------------------------------------------------------------------
# 5. Train
# ---------------------------------------------------------------------------
print("\nTraining Logistic Regression...")
logreg_pipe.fit(X_train, y_train)

print("Training XGBoost (default)...")
xgb_pipe.fit(X_train, y_train)

print("Training XGBoost (regularized)...")
xgb_reg_pipe.fit(X_train, y_train)

# ---------------------------------------------------------------------------
# 6. Evaluate with bootstrap CIs
# ---------------------------------------------------------------------------
def bootstrap_ci(y_true, y_score, metric_fn, n_iter=1000, random_state=42):
    """Return (point_estimate, lower_95, upper_95) using percentile bootstrap."""
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    scores = []
    for _ in range(n_iter):
        idx = rng.integers(0, n, size=n)
        yt = np.array(y_true)[idx]
        ys = np.array(y_score)[idx]
        # skip resamples where only one class is present
        if len(np.unique(yt)) < 2:
            continue
        scores.append(metric_fn(yt, ys))
    point = metric_fn(np.array(y_true), np.array(y_score))
    lower = float(np.percentile(scores, 2.5))
    upper = float(np.percentile(scores, 97.5))
    return point, lower, upper


models = {
    "Logistic Regression":   logreg_pipe,
    "XGBoost (default)":     xgb_pipe,
    "XGBoost (regularized)": xgb_reg_pipe,
}

records = []
for name, pipe in models.items():
    y_prob = pipe.predict_proba(X_test)[:, 1]

    auroc, auroc_lo, auroc_hi = bootstrap_ci(y_test, y_prob, roc_auc_score)
    auprc, auprc_lo, auprc_hi = bootstrap_ci(y_test, y_prob, average_precision_score)

    records.append({
        "model": name,
        "AUROC": round(auroc, 4),
        "AUROC_CI_lower": round(auroc_lo, 4),
        "AUROC_CI_upper": round(auroc_hi, 4),
        "AUPRC": round(auprc, 4),
        "AUPRC_CI_lower": round(auprc_lo, 4),
        "AUPRC_CI_upper": round(auprc_hi, 4),
    })

# ---------------------------------------------------------------------------
# 7. Print results
# ---------------------------------------------------------------------------
results_df = pd.DataFrame(records)

print("\n" + "=" * 70)
print("MODEL COMPARISON — Held-out test set (N = {})".format(len(X_test)))
print("=" * 70)
header = f"{'Model':<25} {'AUROC':>7} {'95% CI':>18}  {'AUPRC':>7} {'95% CI':>18}"
print(header)
print("-" * 70)
for _, row in results_df.iterrows():
    auroc_ci = f"[{row['AUROC_CI_lower']:.4f}, {row['AUROC_CI_upper']:.4f}]"
    auprc_ci = f"[{row['AUPRC_CI_lower']:.4f}, {row['AUPRC_CI_upper']:.4f}]"
    print(f"{row['model']:<25} {row['AUROC']:>7.4f} {auroc_ci:>18}  {row['AUPRC']:>7.4f} {auprc_ci:>18}")
print("=" * 70)

# ---------------------------------------------------------------------------
# 7b. Age subgroup evaluation (40-64 vs 65+)
# ---------------------------------------------------------------------------
test_age = df.loc[X_test.index, "RIDAGEYR"]

age_groups = {
    "40-64": test_age < 65,
    "65+":   test_age >= 65,
}

print("\n" + "=" * 80)
print("AGE SUBGROUP EVALUATION � Held-out test set")
print("=" * 80)
print(f"{'Model':<25} {'Age Group':<10} {'N':>5} {'Pos':>4} {'Prev':>7}  {'AUROC':>7}  {'AUPRC':>7}")
print("-" * 80)

for name, pipe in models.items():
    y_prob_all = pipe.predict_proba(X_test)[:, 1]
    for grp_label, grp_mask in age_groups.items():
        # grp_mask is a Series indexed by X_test.index � align properly
        aligned_mask = grp_mask.reindex(X_test.index).fillna(False).values
        y_true_sub = y_test.values[aligned_mask]
        y_prob_sub = y_prob_all[aligned_mask]
        n   = len(y_true_sub)
        pos = int(y_true_sub.sum())
        if len(np.unique(y_true_sub)) < 2:
            auroc_sub = float("nan")
            auprc_sub = float("nan")
        else:
            auroc_sub = roc_auc_score(y_true_sub, y_prob_sub)
            auprc_sub = average_precision_score(y_true_sub, y_prob_sub)
        print(f"{name:<25} {grp_label:<10} {n:>5} {pos:>4} {pos/n:>6.1%}  {auroc_sub:>7.4f}  {auprc_sub:>7.4f}")

print("=" * 80)

# ---------------------------------------------------------------------------
# 8. Save results
# ---------------------------------------------------------------------------
out_path = RESULTS_DIR / "model_comparison.csv"
results_df.to_csv(out_path, index=False)
print(f"\nResults saved to {out_path}")

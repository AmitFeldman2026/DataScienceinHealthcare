"""
explain.py
==========
SHAP value and SHAP interaction value analysis for the regularized XGBoost
model trained on the NHANES 2011-2014 analytical cohort.

Outputs:
  figures/shap_summary.png       -- beeswarm SHAP summary for all features
  figures/shap_interactions.png  -- mean |SHAP interaction| heatmap for the
                                     four chronic medication classes

Run from project root:
    python src/explain.py
"""

import matplotlib
matplotlib.use("Agg")  # headless rendering — must precede pyplot import

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH    = PROJECT_ROOT / "data" / "nhanes_40plus_clean.csv"
FIGURES_DIR  = PROJECT_ROOT / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)

FEATURE_COLS = [
    "RIDAGEYR",            # continuous
    "total_meds",          # continuous
    "RIAGENDR",            # categorical
    "RIDRETH3",            # categorical
    "is_statin",           # binary
    "is_antihypertensive", # binary
    "is_antidiabetic",     # binary
    "is_corticosteroid",   # binary
]
TARGET_COL = "low_hgs_bmi"

X = df[FEATURE_COLS]
y = df[TARGET_COL]

# ---------------------------------------------------------------------------
# 2. Stratified 80/20 split  (identical seed to train_eval.py)
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
print(f"Positive class prevalence — train: {y_train.mean():.1%} | test: {y_test.mean():.1%}")

# ---------------------------------------------------------------------------
# 3. Preprocessing pipeline  (fit on training set only)
# ---------------------------------------------------------------------------
continuous_features = ["RIDAGEYR", "total_meds"]
categorical_features = ["RIAGENDR", "RIDRETH3"]
binary_features = [
    "is_statin", "is_antihypertensive", "is_antidiabetic", "is_corticosteroid"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("scale",       StandardScaler(),                                  continuous_features),
        ("ohe",         OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_features),
        ("passthrough", "passthrough",                                     binary_features),
    ],
    remainder="drop",
)

# ---------------------------------------------------------------------------
# 4. Regularized XGBoost
# ---------------------------------------------------------------------------
neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
spw = neg_count / pos_count

xgb_pipe = Pipeline([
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

print("\nTraining regularized XGBoost...")
xgb_pipe.fit(X_train, y_train)

# ---------------------------------------------------------------------------
# 5. Extract transformed test features & feature names
# ---------------------------------------------------------------------------
fitted_preprocessor = xgb_pipe.named_steps["preprocessor"]
X_test_transformed  = fitted_preprocessor.transform(X_test)

raw_names = list(fitted_preprocessor.get_feature_names_out())

# Map transformer-prefixed names to clean, publication-ready English labels
_rename = {
    "scale__RIDAGEYR":              "Age",
    "scale__total_meds":            "Total Medications",
    "ohe__RIAGENDR_2.0":            "Female",
    "passthrough__is_statin":           "Statins",
    "passthrough__is_antihypertensive": "Antihypertensive Meds",
    "passthrough__is_antidiabetic":     "Antidiabetic Meds",
    "passthrough__is_corticosteroid":   "Corticosteroids",
}
_ridreth3 = {
    "2.0": "Hispanic (Other)",
    "3.0": "Non-Hisp. White",
    "4.0": "Non-Hisp. Black",
    "6.0": "Non-Hisp. Asian",
    "7.0": "Other/Multi Race",
}

clean_names = []
for n in raw_names:
    if n in _rename:
        clean_names.append(_rename[n])
    elif n.startswith("ohe__RIDRETH3_"):
        suffix = n.split("ohe__RIDRETH3_")[-1]
        clean_names.append(_ridreth3.get(suffix, n))
    else:
        clean_names.append(n)

feature_names = clean_names
print(f"\nTransformed feature names ({len(feature_names)}):")
for i, name in enumerate(feature_names):
    print(f"  [{i}] {name}")

# Locate the four medication columns in the transformed array
MED_FEATURES = {
    "is_statin":           "Statins",
    "is_antihypertensive": "Antihypertensive Meds",
    "is_antidiabetic":     "Antidiabetic Meds",
    "is_corticosteroid":   "Corticosteroids",
}

med_idx   = []
med_labels = []
for col, label in MED_FEATURES.items():
    # passthrough names look like "passthrough__is_statin"
    matches = [i for i, n in enumerate(raw_names) if col in n]
    if not matches:
        raise ValueError(f"Could not find '{col}' in transformed feature names: {feature_names}")
    med_idx.append(matches[0])
    med_labels.append(label)

print(f"\nMedication feature indices: {list(zip(med_labels, med_idx))}")

# ---------------------------------------------------------------------------
# 6. SHAP values
# ---------------------------------------------------------------------------
classifier = xgb_pipe.named_steps["classifier"]
explainer  = shap.TreeExplainer(classifier)

print("\nComputing SHAP values...")
shap_explanation = explainer(X_test_transformed)   # shap.Explanation object
shap_values      = shap_explanation.values         # numpy array (n_samples, n_features)

print("Computing SHAP interaction values (this may take a moment)...")
shap_interaction_values = explainer.shap_interaction_values(X_test_transformed)
# shape: (n_samples, n_features, n_features)

# ---------------------------------------------------------------------------
# 7. Figure 1 — SHAP summary beeswarm
# ---------------------------------------------------------------------------
print("\nSaving shap_summary.png ...")
shap.summary_plot(
    shap_values,
    X_test_transformed,
    feature_names=feature_names,
    show=False,
)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  -> {FIGURES_DIR / 'shap_summary.png'}")

# ---------------------------------------------------------------------------
# 8. Figure 2 — Medication interaction heatmap
# ---------------------------------------------------------------------------
print("Saving shap_interactions.png ...")

# Subset to medication columns: (n_samples, 4, 4)
med_interactions = shap_interaction_values[:, med_idx, :][:, :, med_idx]

# Mean absolute interaction value across samples -> (4, 4)
mean_abs_interactions = np.abs(med_interactions).mean(axis=0)

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(
    mean_abs_interactions,
    xticklabels=med_labels,
    yticklabels=med_labels,
    annot=True,
    fmt=".4f",
    cmap="YlOrRd",
    ax=ax,
    linewidths=0.5,
    linecolor="gray",
)
ax.set_title("Mean |SHAP Interaction Values|\nChronic Medication Classes", fontsize=12)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "shap_interactions.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  -> {FIGURES_DIR / 'shap_interactions.png'}")

# ---------------------------------------------------------------------------
# 9. Terminal summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("SHAP SUMMARY — Chronic Medication Features")
print("=" * 60)
print(f"{'Feature':<20}  Mean |SHAP value|")
print("-" * 40)
for label, idx in zip(med_labels, med_idx):
    mean_abs = np.abs(shap_values[:, idx]).mean()
    print(f"  {label:<18}  {mean_abs:.5f}")

# Strongest off-diagonal interaction
n_med = len(med_idx)
best_val  = -1.0
best_pair = ("", "")
for i in range(n_med):
    for j in range(n_med):
        if i == j:
            continue
        v = mean_abs_interactions[i, j]
        if v > best_val:
            best_val  = v
            best_pair = (med_labels[i], med_labels[j])

print("\n" + "-" * 60)
print("Strongest pairwise interaction (off-diagonal):")
print(f"  {best_pair[0]}  x  {best_pair[1]}  ->  mean |interaction| = {best_val:.5f}")
print("=" * 60)

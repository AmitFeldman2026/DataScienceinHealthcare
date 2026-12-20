"""
test_pipeline.py
================
Pytest suite verifying data leakage prevention, cohort age/feature bounds,
FNIH threshold logic, and physiological feature ranges for the NHANES HGS
prediction pipeline.

Run from project root:
    pytest tests/test_pipeline.py -v
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "nhanes_40plus_clean.csv"

FEATURE_COLS = [
    "RIDAGEYR",
    "total_meds",
    "RIAGENDR",
    "RIDRETH3",
    "is_statin",
    "is_antihypertensive",
    "is_antidiabetic",
    "is_corticosteroid",
]
TARGET_COL = "low_hgs_bmi"


# ---------------------------------------------------------------------------
# Module-scoped fixture — load CSV once for all real-data tests
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cohort():
    return pd.read_csv(DATA_PATH)


# ---------------------------------------------------------------------------
# FNIH helper (mirrors prepare_data.py logic; no CSV dependency)
# ---------------------------------------------------------------------------
def compute_low_hgs_bmi(hgs_bmi: float, gender: int) -> int:
    """Return 1 (low) or 0 (normal) using FNIH cutoffs.

    Parameters
    ----------
    hgs_bmi : float
        MAX_HGS_ONE_HAND / BMXBMI
    gender : int
        1 = Male, 2 = Female
    """
    if gender == 1:
        return 1 if hgs_bmi < 1.00 else 0
    elif gender == 2:
        return 1 if hgs_bmi < 0.56 else 0
    else:
        raise ValueError(f"Unexpected gender code: {gender}")


# ===========================================================================
# Test group 1 — SEQN disjointness (no data leakage)
# ===========================================================================

def test_seqn_disjoint(cohort):
    """Standard 80/20 split with random_state=42 produces disjoint SEQN sets."""
    X = cohort[FEATURE_COLS]
    y = cohort[TARGET_COL]
    X_train, X_test, _, _ = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    train_seqn = set(cohort.loc[X_train.index, "SEQN"])
    test_seqn = set(cohort.loc[X_test.index, "SEQN"])
    assert train_seqn.isdisjoint(test_seqn), (
        "Data leakage: overlapping SEQN values between train and test sets."
    )


@pytest.mark.parametrize("seed", [42, 0, 123])
def test_seqn_disjoint_multiple_seeds(cohort, seed):
    """Property 3: SEQN sets are disjoint for any random seed."""
    X = cohort[FEATURE_COLS]
    y = cohort[TARGET_COL]
    X_train, X_test, _, _ = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )
    train_seqn = set(cohort.loc[X_train.index, "SEQN"])
    test_seqn = set(cohort.loc[X_test.index, "SEQN"])
    assert train_seqn.isdisjoint(test_seqn), (
        f"Data leakage with random_state={seed}: overlapping SEQN values."
    )


# ===========================================================================
# Test group 2 — Cohort age bounds and feature completeness
# ===========================================================================

def test_cohort_age_bounds(cohort):
    """Every participant in the cleaned cohort is aged 40 or older."""
    assert (cohort["RIDAGEYR"] >= 40).all(), (
        "Cohort contains participants younger than 40."
    )


@pytest.mark.parametrize("col", FEATURE_COLS + [TARGET_COL])
def test_no_missing_in_features_or_target(cohort, col):
    """No NaN values in model feature columns or the target."""
    missing = cohort[col].isna().sum()
    assert missing == 0, f"Column '{col}' has {missing} missing value(s)."


# ===========================================================================
# Test group 3 — FNIH boundary logic (synthetic data, exact cutoffs)
# ===========================================================================

@pytest.mark.parametrize(
    "hgs_bmi, gender, expected",
    [
        # Male boundary cases (threshold = 1.00, strict less-than)
        (0.99, 1, 1),   # below threshold → low
        (1.00, 1, 0),   # at threshold → NOT low
        (1.01, 1, 0),   # above threshold → NOT low
        # Female boundary cases (threshold = 0.56, strict less-than)
        (0.55, 2, 1),   # below threshold → low
        (0.56, 2, 0),   # at threshold → NOT low
        (0.57, 2, 0),   # above threshold → NOT low
    ],
)
def test_fnih_boundary_logic(hgs_bmi, gender, expected):
    """FNIH cutoff produces correct low_hgs_bmi at and around each threshold."""
    result = compute_low_hgs_bmi(hgs_bmi, gender)
    assert result == expected, (
        f"gender={gender}, HGS_BMI={hgs_bmi}: expected {expected}, got {result}."
    )


@pytest.mark.parametrize("gender, bmi, threshold", [
    (1, 25.0, 1.00),   # male: threshold × bmi = 25.0 kg
    (2, 25.0, 0.56),   # female: threshold × bmi = 14.0 kg
])
def test_fnih_monotonicity(gender, bmi, threshold):
    """Property 1: increasing MAX_HGS_ONE_HAND never flips low_hgs_bmi from 0 → 1."""
    # Scan from just above the threshold to 2× bmi (physiologically generous range)
    hgs_values = np.arange(threshold * bmi + 0.01, 2 * bmi, 0.5)
    labels = [compute_low_hgs_bmi(hgs / bmi, gender) for hgs in hgs_values]
    # Once a 0 appears in the sequence it must never be followed by a 1
    saw_zero = False
    for label in labels:
        if label == 0:
            saw_zero = True
        if saw_zero and label == 1:
            pytest.fail(
                f"Monotonicity violated for gender={gender}: label flipped 0→1 "
                f"while increasing HGS."
            )


# ===========================================================================
# Test group 4 — Physiological bounds (real data)
# ===========================================================================

def test_bmi_range(cohort):
    """BMI values are within the physiologically plausible range [10, 100]."""
    assert (cohort["BMXBMI"] >= 10).all(), "BMI below 10 detected."
    assert (cohort["BMXBMI"] <= 100).all(), "BMI above 100 detected."


def test_age_range(cohort):
    """Age values are within [40, 120]."""
    assert (cohort["RIDAGEYR"] >= 40).all(), "Age below 40 detected."
    assert (cohort["RIDAGEYR"] <= 120).all(), "Age above 120 detected."


def test_hgs_range(cohort):
    """MAX_HGS_ONE_HAND values are positive and within [0, 150] kg."""
    assert (cohort["MAX_HGS_ONE_HAND"] > 0).all(), "Non-positive HGS value detected."
    assert (cohort["MAX_HGS_ONE_HAND"] <= 150).all(), "HGS above 150 kg detected."


@pytest.mark.parametrize(
    "col",
    ["is_statin", "is_antihypertensive", "is_antidiabetic", "is_corticosteroid", "low_hgs_bmi"],
)
def test_binary_indicators(cohort, col):
    """Binary columns contain only 0 and 1."""
    invalid = ~cohort[col].isin([0, 1])
    assert invalid.sum() == 0, (
        f"Column '{col}' has {invalid.sum()} value(s) outside {{0, 1}}."
    )

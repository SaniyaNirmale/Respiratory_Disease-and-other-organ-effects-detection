"""
src/data/preprocessing.py
==========================
Feature engineering, normalisation, and train/val/test splitting
for the tabular (MIMIC-IV) side of the pipeline.
"""

import logging
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT, SEED, DISEASE_LABELS,
    SPLITS_DIR, PROCESSED_DIR, DEMOGRAPHIC_FEATURES,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

# ---------------------------------------------------------------------------
# Categorical columns to encode
# ---------------------------------------------------------------------------
CAT_COLS = [
    "gender",
    "admission_type",
    "admission_location",
    "insurance",
    "language",
    "marital_status",
    "race",
    "anchor_year_group",
    "first_careunit",
]


# ---------------------------------------------------------------------------
# Main preprocessing function
# ---------------------------------------------------------------------------

def preprocess_tabular(
    master_df: pd.DataFrame,
    target_col: str = "disease_label_idx",
    apply_smote: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list, list]:
    """
    Full preprocessing pipeline:
      1. Drop non-feature columns
      2. Encode categoricals
      3. Impute missing values
      4. Standardise numerics
      5. Train / val / test split
      6. Optionally apply SMOTE on train set

    Returns
    -------
    X_train, X_val, X_test (pd.DataFrame)
    y_train, y_val, y_test (pd.Series)
    numeric_cols (list)
    cat_cols_present (list)
    """
    df = master_df.copy()

    # Drop ID / datetime / text columns that are not features
    drop_cols = [
        "subject_id", "hadm_id", "stay_id",
        "admittime", "dischtime",
        "disease_label",        # string version
        "admit_provider_id",
        "discharge_location",
        "edregtime", "edouttime",
    ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    y = df.pop(target_col)

    # Identify column types
    cat_cols_present = [c for c in CAT_COLS if c in df.columns]
    num_cols = [c for c in df.columns if c not in cat_cols_present]

    # ----- Force numeric coercion -----
    # OMR columns (e.g. blood_pressure) can contain strings like '142/85'.
    # Parse systolic (first number) and drop columns that remain non-numeric.
    bad_cols = []
    for col in num_cols:
        if df[col].dtype == object:
            # Try to extract first numeric token (handles '142/85' → 142)
            coerced = df[col].astype(str).str.extract(r"([\d.]+)", expand=False)
            df[col] = pd.to_numeric(coerced, errors="coerce")
            if df[col].isna().all():
                bad_cols.append(col)

    if bad_cols:
        logger.warning(f"Dropping {len(bad_cols)} unparseable columns: {bad_cols[:5]} …")
        df  = df.drop(columns=bad_cols)
        num_cols = [c for c in num_cols if c not in bad_cols]

    logger.info(f"Numeric features: {len(num_cols)}  |  Categorical features: {len(cat_cols_present)}")

    # ----- Encode categoricals -----
    ord_enc = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )
    df[cat_cols_present] = ord_enc.fit_transform(df[cat_cols_present].astype(str))

    # ----- Impute -----
    num_imputer = SimpleImputer(strategy="median")
    cat_imputer = SimpleImputer(strategy="most_frequent")

    df[num_cols]         = num_imputer.fit_transform(df[num_cols])
    if cat_cols_present:
        df[cat_cols_present] = cat_imputer.fit_transform(df[cat_cols_present])

    # ----- Standardise numerics -----
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    # ----- Split -----
    # Stratify only if every class has >= 2 members
    test_ratio = TEST_SPLIT
    val_ratio  = VAL_SPLIT / (TRAIN_SPLIT + VAL_SPLIT)

    min_class_count = y.value_counts().min()
    use_stratify    = min_class_count >= 2
    if not use_stratify:
        logger.warning(
            f"Some classes have < 2 samples (min={min_class_count}). "
            "Falling back to non-stratified split."
        )

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        df, y,
        test_size=test_ratio,
        random_state=SEED,
        stratify=y if use_stratify else None,
    )

    min_tv = y_trainval.value_counts().min()
    use_stratify_val = min_tv >= 2
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=val_ratio,
        random_state=SEED,
        stratify=y_trainval if use_stratify_val else None,
    )

    logger.info(f"Split sizes → train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")

    # ----- SMOTE (on train only) -----
    if apply_smote and len(X_train) > 10:
        minority_count = y_train.value_counts().min()
        k = min(5, minority_count - 1)
        if k >= 1:
            sm = SMOTE(random_state=SEED, k_neighbors=k)
            try:
                X_train_arr, y_train_arr = sm.fit_resample(X_train, y_train)
                X_train = pd.DataFrame(X_train_arr, columns=X_train.columns)
                y_train = pd.Series(y_train_arr, name=target_col)
                logger.info(
                    f"After SMOTE → train: {len(X_train)} | "
                    f"dist: {pd.Series(y_train).value_counts().to_dict()}"
                )
            except Exception as e:
                logger.warning(f"SMOTE failed ({e}), skipping.")
        else:
            logger.warning("SMOTE skipped: not enough minority samples.")

    return X_train, X_val, X_test, y_train, y_val, y_test, num_cols, cat_cols_present


def save_splits(X_train, X_val, X_test, y_train, y_val, y_test, out_dir: Path = SPLITS_DIR):
    """Save processed splits to CSV."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, X, y in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
        split = X.copy()
        split["label"] = y.values
        split.to_csv(out_dir / f"{name}.csv", index=False)
        logger.info(f"Saved {name}.csv ({len(split)} rows) → {out_dir}")


if __name__ == "__main__":
    master_path = PROCESSED_DIR / "patient_master.csv"
    if not master_path.exists():
        logger.error(f"Run mimic_loader.py first to generate {master_path}")
    else:
        df = pd.read_csv(master_path)
        X_tr, X_v, X_te, y_tr, y_v, y_te, num_cols, cat_cols = preprocess_tabular(df)
        save_splits(X_tr, X_v, X_te, y_tr, y_v, y_te)
        print(f"Feature count: {X_tr.shape[1]}")
        print(f"Train label dist:\n{pd.Series(y_tr).value_counts()}")

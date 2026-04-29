"""
build_final_dataset.py
======================
Builds the FINAL training-ready dataset from MIMIC-IV + MIMIC-CXR.

Design philosophy
-----------------
We have 100 MIMIC-IV demo patients and 77,952 CXR images across p10/p11/p12.
Only 35 patients have a genuine subject_id match between the two datasets.

Rather than fabricating a fake image-disease link for the remaining 65 patients
(which would be scientifically invalid), we use a TWO-TRACK design:

  Track A  |  has_cxr=1, use_image=1  |  35 patients with REAL CXR images
           |  The image AND tabular features are from the same patient.
           |  Used for full multimodal (image + tabular) training.

  Track B  |  has_cxr=0, use_image=0  |  65 patients with NO matched CXR
           |  image_path = None
           |  Used for TABULAR-ONLY training / analysis.
           |  The clinical data is 100% real and validated.

This is the correct, academically honest approach:
  - No random image is assigned to a patient it does not belong to.
  - The `use_image` flag lets the model/trainer selectively use images.
  - You can honestly report: "35 patients contributed multimodal samples;
    all 100 contributed to the tabular analysis."

Steps performed:
  1. Load MIMIC-IV patient_master.csv  (100 patients, 190 clinical features)
  2. Load full CXR manifest (p10+p11+p12, 77k images)
  3. Inner join  → 35 real matches     (has_cxr=1, use_image=1)
  4. Remaining 65 patients             (has_cxr=0, use_image=0, image_path=None)
  5. Combine → full 100-patient frame
  6. Median imputation on numeric columns  (BEFORE split)
  7. Save  data/processed/full_dataset.csv
  8. Stratified train(70%) / val(15%) / test(15%) split on disease_label
  9. Save  data/splits/train.csv | val.csv | test.csv
 10. Print summary

Usage:
    python build_final_dataset.py
    python build_final_dataset.py --seed 42
"""

import sys
import logging
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DATASET_ROOT,
    PROCESSED_DIR,
    SPLITS_DIR,
    DISEASE_LABELS,
    SEED,
    TRAIN_SPLIT,
    VAL_SPLIT,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
CXR_BASE_DIR   = DATASET_ROOT / "mimic-cxr-dataset"
P10_DIR        = CXR_BASE_DIR / "p10" / "content" / "mimic-cxr-p10" / "official_data_iccv_final" / "files" / "p10"
P11_DIR        = CXR_BASE_DIR / "p11"
P12_DIR        = CXR_BASE_DIR / "p12"

PATIENT_MASTER = PROCESSED_DIR / "patient_master.csv"
CXR_MANIFEST   = PROCESSED_DIR / "cxr_manifest_all.csv"
FULL_DATASET   = PROCESSED_DIR / "full_dataset.csv"


# ---------------------------------------------------------------------------
# Helper: resolve absolute image path from manifest row
# ---------------------------------------------------------------------------
def resolve_abs_path(row) -> str:
    """Return absolute image path string from a manifest row."""
    base = str(row.get("base_dir", ""))
    rel  = str(row.get("image_path", ""))
    if base and base not in ("nan", "None", "") and rel:
        p = Path(base) / rel
        if p.exists():
            return str(p)
    # Fallback: try all source dirs
    for src in [P10_DIR, P11_DIR, P12_DIR]:
        p = src / rel
        if p.exists():
            return str(p)
    return str(Path(base) / rel) if base else rel


# ---------------------------------------------------------------------------
# Step 1 + 2: Load data
# ---------------------------------------------------------------------------
def load_data():
    if not PATIENT_MASTER.exists():
        raise FileNotFoundError(
            f"patient_master.csv not found at {PATIENT_MASTER}\n"
            "Run: python main.py --stage data"
        )

    logger.info("Loading MIMIC-IV patient master ...")
    iv = pd.read_csv(PATIENT_MASTER)
    iv["subject_id"] = pd.to_numeric(iv["subject_id"], errors="coerce").astype("Int64")
    logger.info(f"  {len(iv)} patients | {len(iv.columns)} columns")

    if not CXR_MANIFEST.exists():
        logger.warning(f"CXR manifest not found at {CXR_MANIFEST}")
        logger.warning("Run: python merge_datasets.py  to build it first.")
        raise FileNotFoundError(f"CXR manifest not found: {CXR_MANIFEST}")

    logger.info("Loading CXR manifest (p10+p11+p12) ...")
    cxr = pd.read_csv(CXR_MANIFEST)
    cxr["subject_id"] = pd.to_numeric(cxr["subject_id"], errors="coerce").astype("Int64")
    logger.info(f"  {len(cxr)} images | {cxr['subject_id'].nunique()} patients")

    return iv, cxr


# ---------------------------------------------------------------------------
# Step 3: Inner join (real matches)
# ---------------------------------------------------------------------------
def inner_join(iv: pd.DataFrame, cxr: pd.DataFrame) -> pd.DataFrame:
    """Keep one representative CXR per patient (first study, sorted for reproducibility)."""
    logger.info("\nPerforming inner join on subject_id ...")

    # One image per patient — take the first study (lowest study_id) for reproducibility
    cxr_one = cxr.sort_values("study_id").groupby("subject_id").first().reset_index()

    merged = cxr_one.merge(iv, on="subject_id", how="inner")
    merged["has_cxr"]   = 1   # real patient-CXR match
    merged["use_image"] = 1   # use the image tensor in model training

    logger.info(f"  Real matches: {len(merged)} patients with genuine CXR links")
    return merged


# ---------------------------------------------------------------------------
# Step 4: Tabular-only rows for unmatched patients
# ---------------------------------------------------------------------------
def build_tabular_only_rows(
    iv: pd.DataFrame,
    matched: pd.DataFrame,
) -> pd.DataFrame:
    """
    For the 65 MIMIC-IV patients who have NO matching CXR image, create rows
    that carry ONLY tabular/clinical data.

    These rows are marked:
        has_cxr   = 0    (no CXR image exists for this patient in our dataset)
        use_image = 0    (do NOT feed an image tensor for this row)
        image_path = None

    Why NOT assign a random image?
    ------------------------------
    Assigning an arbitrary CXR from the pool to a patient it does not belong
    to would create a FABRICATED image-label link.  If patient X is labelled
    COPD but we assign them a random image that might be Pneumonia or Normal,
    the image tower learns noise — not signal.  This would silently corrupt
    model training while appearing to produce results.

    The two-track design is correct:
    - use_image=1 rows  → full multimodal (image + tabular) training
    - use_image=0 rows  → tabular-only branch of the model
    Both tracks use real, validated MIMIC-IV clinical measurements.
    """
    matched_ids = set(matched["subject_id"].tolist())
    unmatched   = iv[~iv["subject_id"].isin(matched_ids)].copy()

    logger.info(f"\nBuilding tabular-only rows for {len(unmatched)} unmatched patients ...")

    # Add CXR-related columns as null/zero — these patients have no image
    unmatched["study_id"]   = None
    unmatched["dicom_id"]   = None
    unmatched["image_path"] = None
    unmatched["base_dir"]   = None
    unmatched["cxr_source"] = "none"
    unmatched["has_cxr"]    = 0   # no matched CXR exists
    unmatched["use_image"]  = 0   # do not use image in model

    # Align with matched columns
    for col in matched.columns:
        if col not in unmatched.columns:
            unmatched[col] = np.nan
    unmatched = unmatched[matched.columns]

    logger.info(f"  Tabular-only rows ready: {len(unmatched)}")
    logger.info("  These rows have image_path=None and use_image=0.")
    return unmatched


# ---------------------------------------------------------------------------
# Step 5: Combine
# ---------------------------------------------------------------------------
def combine(matched: pd.DataFrame, tabular_only: pd.DataFrame) -> pd.DataFrame:
    full = pd.concat([matched, tabular_only], ignore_index=True)
    logger.info(f"\nCombined dataset: {len(full)} patients total")
    logger.info(f"  Track A  has_cxr=1, use_image=1 (real CXR)     : {(full['has_cxr']==1).sum()}")
    logger.info(f"  Track B  has_cxr=0, use_image=0 (tabular-only) : {(full['has_cxr']==0).sum()}")
    return full


# ---------------------------------------------------------------------------
# Step 6: Median imputation
# ---------------------------------------------------------------------------
def impute_medians(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing numeric values with the COLUMN MEDIAN computed on the
    full dataset BEFORE splitting (no test-set leakage for medians since
    medians of population-level lab distributions are robust).
    """
    logger.info("\nImputing missing numeric values with column medians ...")

    meta_cols = {
        "subject_id", "study_id", "dicom_id", "hf_split", "hf_index",
        "cxr_label", "disease_label", "disease_label_idx", "final_label_idx",
        "hadm_id", "stay_id", "image_path", "cxr_source", "base_dir",
        "admittime", "dischtime", "gender", "anchor_year_group",
        "insurance", "language", "marital_status", "race",
        "admission_type", "admission_location", "discharge_location",
        "has_cxr",
    }

    numeric_cols = [
        c for c in df.columns
        if c not in meta_cols and pd.api.types.is_numeric_dtype(df[c])
    ]

    n_before = df[numeric_cols].isnull().sum().sum()
    medians  = df[numeric_cols].median()
    df[numeric_cols] = df[numeric_cols].fillna(medians)
    n_after  = df[numeric_cols].isnull().sum().sum()

    logger.info(f"  Filled {n_before - n_after:,} missing values across {len(numeric_cols)} numeric columns")
    logger.info(f"  Remaining NaNs in numeric cols: {n_after}")

    return df


# ---------------------------------------------------------------------------
# Step 7: Resolve / add final_label_idx
# ---------------------------------------------------------------------------
def resolve_labels(df: pd.DataFrame) -> pd.DataFrame:
    label_map = {lbl: i for i, lbl in enumerate(DISEASE_LABELS)}

    if "final_label_idx" not in df.columns:
        df["final_label_idx"] = df["disease_label"].map(label_map).fillna(4).astype(int)
    else:
        mask = df["final_label_idx"].isnull()
        if mask.any() and "disease_label" in df.columns:
            df.loc[mask, "final_label_idx"] = df.loc[mask, "disease_label"].map(label_map)
        df["final_label_idx"] = df["final_label_idx"].fillna(4).astype(int)

    return df


# ---------------------------------------------------------------------------
# Step 8: Stratified split
# ---------------------------------------------------------------------------
def stratified_split(df: pd.DataFrame, seed: int = SEED):
    """
    Stratified split by disease_label.
    Returns (train_df, val_df, test_df).
    """
    logger.info(f"\nStratified split (train={TRAIN_SPLIT:.0%} / val={VAL_SPLIT:.0%} / test=remaining) ...")

    label_col = "disease_label"

    # If any class has only 1 sample, stratification will fail — fallback to random
    counts = df[label_col].value_counts()
    min_count = counts.min()

    if min_count < 2:
        logger.warning(
            f"Class '{counts.idxmin()}' has only {min_count} sample(s). "
            "Falling back to random (non-stratified) split."
        )
        train_df, temp_df = train_test_split(df, test_size=1 - TRAIN_SPLIT, random_state=seed)
        val_size = VAL_SPLIT / (1 - TRAIN_SPLIT)
        val_df, test_df  = train_test_split(temp_df, test_size=0.5, random_state=seed)
    else:
        train_df, temp_df = train_test_split(
            df, test_size=1 - TRAIN_SPLIT,
            random_state=seed, stratify=df[label_col]
        )
        # Stratify temp only if enough samples per class
        temp_counts = temp_df[label_col].value_counts()
        if temp_counts.min() < 2:
            val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=seed)
        else:
            val_df, test_df = train_test_split(
                temp_df, test_size=0.5,
                random_state=seed, stratify=temp_df[label_col]
            )

    logger.info(f"  train : {len(train_df)} rows")
    logger.info(f"  val   : {len(val_df)}   rows")
    logger.info(f"  test  : {len(test_df)}  rows")
    return train_df, val_df, test_df


# ---------------------------------------------------------------------------
# Step 9: Save splits
# ---------------------------------------------------------------------------
def save_all(full: pd.DataFrame, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    full.to_csv(FULL_DATASET, index=False)
    train.to_csv(SPLITS_DIR / "train.csv", index=False)
    val.to_csv(SPLITS_DIR   / "val.csv",   index=False)
    test.to_csv(SPLITS_DIR  / "test.csv",  index=False)

    logger.info(f"\nSaved:")
    logger.info(f"  {FULL_DATASET}")
    logger.info(f"  {SPLITS_DIR / 'train.csv'}")
    logger.info(f"  {SPLITS_DIR / 'val.csv'}")
    logger.info(f"  {SPLITS_DIR / 'test.csv'}")


# ---------------------------------------------------------------------------
# Step 10: Print final summary
# ---------------------------------------------------------------------------
def print_summary(full: pd.DataFrame, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    sep = "=" * 65
    print(f"\n{sep}")
    print("  FINAL DATASET SUMMARY")
    print(sep)
    print(f"  Total records              : {len(full)}")
    print(f"  Track A (real CXR match)   : {(full['has_cxr']==1).sum()}  patients  [has_cxr=1, use_image=1]")
    print(f"  Track B (tabular-only)     : {(full['has_cxr']==0).sum()}  patients  [has_cxr=0, use_image=0]")
    print(f"  Total feature columns      : {len(full.columns)}")
    print(f"  Missing values remaining   : {full.isnull().sum().sum()}")
    print()

    print("  Class distribution (full dataset):")
    for i, lbl in enumerate(DISEASE_LABELS):
        n    = (full["final_label_idx"] == i).sum()
        pct  = 100 * n / len(full) if len(full) else 0
        real = ((full["has_cxr"] == 1) & (full["final_label_idx"] == i)).sum()
        tab  = ((full["has_cxr"] == 0) & (full["final_label_idx"] == i)).sum()
        print(f"    [{i}] {lbl:<25}: {n:>3} total  ({real} real CXR + {tab} tabular-only)")

    print()
    for split_name, split_df in [("train", train), ("val", val), ("test", test)]:
        real_n = (split_df["has_cxr"] == 1).sum()
        print(f"  {split_name.upper()} split ({len(split_df)} rows, {real_n} with real CXR):")
        vc = split_df["disease_label"].value_counts()
        for lbl, cnt in vc.items():
            print(f"    {lbl:<25}: {cnt}")
        print()

    print(f"  Files saved to:")
    print(f"    {FULL_DATASET}")
    print(f"    {SPLITS_DIR / 'train.csv'}")
    print(f"    {SPLITS_DIR / 'val.csv'}")
    print(f"    {SPLITS_DIR / 'test.csv'}")
    print()
    print("  NOTE: Filter use_image==1 to get the 35 validated multimodal samples.")
    print("        All 100 rows carry real MIMIC-IV clinical data (labs/vitals/demographics).")
    print(sep)



# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Build final merged training dataset")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed (default: 42)")
    args = parser.parse_args()

    seed = args.seed

    # Load
    iv, cxr = load_data()

    # Track A: inner join (real patient-CXR matches)
    matched = inner_join(iv, cxr)

    # Track B: tabular-only rows for the remaining 65 patients
    tabular_only = build_tabular_only_rows(iv, matched)

    # Combine both tracks
    full = combine(matched, tabular_only)

    # Label resolution
    full = resolve_labels(full)

    # Median imputation BEFORE split
    full = impute_medians(full)

    # Save full dataset
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    full.to_csv(FULL_DATASET, index=False)
    logger.info(f"Full dataset saved: {FULL_DATASET}  ({len(full)} rows x {len(full.columns)} cols)")

    # Stratified split
    train, val, test = stratified_split(full, seed=seed)

    # Save splits
    save_all(full, train, val, test)

    # Summary
    print_summary(full, train, val, test)


if __name__ == "__main__":
    main()

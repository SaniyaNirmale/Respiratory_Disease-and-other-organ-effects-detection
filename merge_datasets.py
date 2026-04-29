"""
merge_datasets.py
=================
Merges MIMIC-IV clinical data with MIMIC-CXR images from p10, p11, and p12
directories, linked by the shared `subject_id`.

This produces a single final `linked_manifest.csv` containing:
  - CXR image paths (relative, for all matched patients)
  - All MIMIC-IV clinical features (labs, vitals, demographics)
  - Disease labels (ICD-derived + CXR-label)

Usage:
    python merge_datasets.py                  # merge all (p10 + p11 + p12)
    python merge_datasets.py --rebuild        # force rebuild even if cached
    python merge_datasets.py --report         # show statistics only
    python merge_datasets.py --summary        # print final manifest summary

Output:
    data/processed/cxr_manifest_all.csv       # all CXR paths (p10+p11+p12)
    data/processed/linked_manifest.csv        # final merged dataset
    data/processed/merge_report.txt           # statistics report
"""

import sys
import logging
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Setup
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
# CXR Dataset roots
# ---------------------------------------------------------------------------
CXR_BASE_DIR = DATASET_ROOT / "mimic-cxr-dataset"

# p10 has deep nesting; p11 and p12 are directly structured
P10_DIR = CXR_BASE_DIR / "p10" / "content" / "mimic-cxr-p10" / "official_data_iccv_final" / "files" / "p10"
P11_DIR = CXR_BASE_DIR / "p11"
P12_DIR = CXR_BASE_DIR / "p12"

# Mapping: prefix → directory
CXR_DIRS = {
    "p10": P10_DIR,
    "p11": P11_DIR,
    "p12": P12_DIR,
}

# ---------------------------------------------------------------------------
# Step 1 : Scan all CXR directories and build a unified image manifest
# ---------------------------------------------------------------------------

def scan_cxr_directory(base_path: Path, prefix: str) -> pd.DataFrame:
    """
    Recursively scan a CXR directory and extract (subject_id, study_id, image_path).

    Expected structure:
        base_path / p[subject_id] / s[study_id] / *.jpg

    Returns a DataFrame with columns:
        subject_id | study_id | dicom_id | image_path | cxr_source
    where `image_path` is relative to base_path.
    """
    rows = []
    img_exts = {".jpg", ".jpeg", ".png"}

    if not base_path.exists():
        logger.warning(f"  [{prefix}] Directory not found: {base_path}")
        return pd.DataFrame()

    logger.info(f"  [{prefix}] Scanning: {base_path}")

    patient_dirs = [d for d in base_path.iterdir() if d.is_dir() and d.name.startswith("p")]
    logger.info(f"  [{prefix}] Found {len(patient_dirs)} patient directories")

    for patient_dir in patient_dirs:
        patient_name = patient_dir.name  # e.g. "p10012345"
        # Extract numeric part after leading 'p'
        num_part = patient_name[1:]
        if not num_part.isdigit():
            continue
        subject_id = int(num_part)

        # Each sub-directory is a study (s[study_id])
        for study_dir in patient_dir.iterdir():
            if not study_dir.is_dir():
                continue
            study_name = study_dir.name   # e.g. "s58117097"
            if not study_name.startswith("s"):
                continue
            study_id_str = study_name[1:]
            if not study_id_str.isdigit():
                continue
            study_id = study_id_str

            # Collect images
            for img_file in study_dir.iterdir():
                if img_file.suffix.lower() in img_exts:
                    rows.append({
                        "subject_id":  subject_id,
                        "study_id":    study_id,
                        "dicom_id":    img_file.stem,
                        "image_path":  str(img_file.relative_to(base_path)),
                        "cxr_source":  prefix,
                        "base_dir":    str(base_path),
                    })

    df = pd.DataFrame(rows)
    if len(df) > 0:
        logger.info(
            f"  [{prefix}] ✓ {len(df)} images | "
            f"{df['subject_id'].nunique()} unique patients | "
            f"{df['study_id'].nunique()} unique studies"
        )
    else:
        logger.warning(f"  [{prefix}] No images found.")
    return df


def build_full_cxr_manifest(save_path: Path = None) -> pd.DataFrame:
    """
    Scan p10, p11, and p12 directories and combine into one manifest.
    """
    logger.info("=" * 60)
    logger.info("Building full CXR manifest (p10 + p11 + p12) ...")
    logger.info("=" * 60)

    all_dfs = []
    for prefix, base_path in CXR_DIRS.items():
        df = scan_cxr_directory(base_path, prefix)
        if len(df) > 0:
            all_dfs.append(df)

    if not all_dfs:
        logger.error("No CXR images found in any directory!")
        return pd.DataFrame()

    combined = pd.concat(all_dfs, ignore_index=True)

    # Remove duplicates (same subject + study + dicom)
    before = len(combined)
    combined = combined.drop_duplicates(subset=["subject_id", "study_id", "dicom_id"])
    if before != len(combined):
        logger.info(f"Removed {before - len(combined)} duplicate entries")

    logger.info(f"\nFull CXR manifest: {len(combined)} images total")
    logger.info(f"  Unique patients : {combined['subject_id'].nunique()}")
    logger.info(f"  Unique studies  : {combined['study_id'].nunique()}")
    logger.info(f"  Source breakdown:")
    for src, cnt in combined['cxr_source'].value_counts().items():
        n_pat = combined[combined['cxr_source'] == src]['subject_id'].nunique()
        logger.info(f"    {src}: {cnt} images  ({n_pat} patients)")

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(save_path, index=False)
        logger.info(f"\nCXR manifest saved → {save_path}")

    return combined


# ---------------------------------------------------------------------------
# Step 2 : Load MIMIC-IV clinical patient master
# ---------------------------------------------------------------------------

def load_patient_master(path: Path = None) -> pd.DataFrame:
    """Load the MIMIC-IV patient_master.csv."""
    if path is None:
        path = PROCESSED_DIR / "patient_master.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"patient_master.csv not found at {path}\n"
            "Run: python main.py --stage data\n"
            "This builds the MIMIC-IV clinical feature table."
        )

    df = pd.read_csv(path)
    df["subject_id"] = pd.to_numeric(df["subject_id"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["subject_id"])

    logger.info(f"\nMIMIC-IV patient_master loaded: {len(df)} patients")
    logger.info(f"  Columns: {len(df.columns)}")
    if "disease_label" in df.columns:
        logger.info(f"  Label distribution:\n{df['disease_label'].value_counts().to_string()}")

    return df


# ---------------------------------------------------------------------------
# Step 3 : Merge (INNER JOIN on subject_id)
# ---------------------------------------------------------------------------

def merge_datasets(
    cxr_manifest: pd.DataFrame,
    patient_master: pd.DataFrame,
    drop_no_cxr: bool = False,
    save_path: Path = None,
) -> pd.DataFrame:
    """
    Inner-join CXR manifest with MIMIC-IV patient master on subject_id.

    Result: one row per (subject_id, study_id, dicom_id) with all clinical cols.
    """
    logger.info("\n" + "=" * 60)
    logger.info("Merging CXR manifest with MIMIC-IV clinical data ...")
    logger.info("=" * 60)

    cxr_manifest["subject_id"]   = pd.to_numeric(cxr_manifest["subject_id"],   errors="coerce").astype("Int64")
    patient_master["subject_id"] = pd.to_numeric(patient_master["subject_id"], errors="coerce").astype("Int64")

    cxr_subjects  = set(cxr_manifest["subject_id"].dropna().unique())
    iv_subjects   = set(patient_master["subject_id"].dropna().unique())
    common        = cxr_subjects & iv_subjects
    only_cxr      = cxr_subjects - iv_subjects
    only_iv       = iv_subjects  - cxr_subjects

    logger.info(f"  CXR patients      : {len(cxr_subjects):>6,}")
    logger.info(f"  MIMIC-IV patients : {len(iv_subjects):>6,}")
    logger.info(f"  Common (matched)  : {len(common):>6,}  ← these get merged")
    logger.info(f"  CXR-only (skipped): {len(only_cxr):>6,}")
    logger.info(f"  IV-only (skipped) : {len(only_iv):>6,}")

    # Inner join: only keep patients present in BOTH datasets
    linked = cxr_manifest.merge(patient_master, on="subject_id", how="inner")

    logger.info(f"\nMerged result: {len(linked)} rows  |  "
                f"{linked['subject_id'].nunique()} unique patients")

    # ---------- Label resolution ----------
    # Add default hf_index and hf_split columns for compatibility
    if "hf_index" not in linked.columns:
        linked["hf_index"] = -1          # -1 = local disk image
    if "hf_split" not in linked.columns:
        linked["hf_split"] = "local"
    if "cxr_label" not in linked.columns:
        linked["cxr_label"] = "__USE_ICD__"

    # Override uncertain CXR label with ICD-derived label
    mask = linked["cxr_label"] == "__USE_ICD__"
    if "disease_label" in linked.columns:
        linked.loc[mask, "cxr_label"] = linked.loc[mask, "disease_label"]

    # Map to integer index
    label_map = {lbl: i for i, lbl in enumerate(DISEASE_LABELS)}
    linked["final_label_idx"] = linked["cxr_label"].map(label_map)
    if "disease_label_idx" in linked.columns:
        linked["final_label_idx"] = linked["final_label_idx"].fillna(
            linked["disease_label_idx"]
        )
    linked["final_label_idx"] = linked["final_label_idx"].fillna(0).astype(int)

    # ---------- Final label distribution ----------
    logger.info("\nFinal label distribution:")
    for i, lbl in enumerate(DISEASE_LABELS):
        n = (linked["final_label_idx"] == i).sum()
        logger.info(f"  [{i}] {lbl:<25} : {n}")

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        linked.to_csv(save_path, index=False)
        logger.info(f"\nLinked manifest saved → {save_path}")

    return linked


# ---------------------------------------------------------------------------
# Step 4 : Save train/val/test splits
# ---------------------------------------------------------------------------

def save_splits(linked: pd.DataFrame) -> None:
    """Subject-level train/val/test split and save CSVs."""
    unique_subjects = linked["subject_id"].unique()
    rng = np.random.default_rng(SEED)
    rng.shuffle(unique_subjects)

    n       = len(unique_subjects)
    n_train = int(n * TRAIN_SPLIT)
    n_val   = int(n * VAL_SPLIT)

    train_subs = set(unique_subjects[:n_train])
    val_subs   = set(unique_subjects[n_train : n_train + n_val])
    test_subs  = set(unique_subjects[n_train + n_val :])

    train_df = linked[linked["subject_id"].isin(train_subs)].copy()
    val_df   = linked[linked["subject_id"].isin(val_subs)].copy()
    test_df  = linked[linked["subject_id"].isin(test_subs)].copy()

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(SPLITS_DIR / "linked_train.csv", index=False)
    val_df.to_csv(SPLITS_DIR   / "linked_val.csv",   index=False)
    test_df.to_csv(SPLITS_DIR  / "linked_test.csv",  index=False)

    logger.info(f"\nSubject-level split:")
    logger.info(f"  train: {len(train_subs)} subjects / {len(train_df)} rows")
    logger.info(f"  val  : {len(val_subs)}   subjects / {len(val_df)}   rows")
    logger.info(f"  test : {len(test_subs)}  subjects / {len(test_df)}  rows")
    logger.info(f"  Splits saved → {SPLITS_DIR}")


# ---------------------------------------------------------------------------
# Step 5 : Write text report
# ---------------------------------------------------------------------------

def write_report(
    cxr_manifest: pd.DataFrame,
    patient_master: pd.DataFrame,
    linked: pd.DataFrame,
    report_path: Path,
) -> None:
    """Write a human-readable merge statistics report."""
    lines = []
    lines.append("=" * 70)
    lines.append("MIMIC-IV + MIMIC-CXR Dataset Merge Report")
    lines.append("=" * 70)

    lines.append("\n--- CXR Manifest (p10 + p11 + p12) ---")
    lines.append(f"Total images        : {len(cxr_manifest):,}")
    lines.append(f"Unique patients     : {cxr_manifest['subject_id'].nunique():,}")
    lines.append(f"Unique studies      : {cxr_manifest['study_id'].nunique():,}")
    if 'cxr_source' in cxr_manifest.columns:
        lines.append("\nImages per source:")
        for src, cnt in cxr_manifest['cxr_source'].value_counts().items():
            n_pat = cxr_manifest[cxr_manifest['cxr_source'] == src]['subject_id'].nunique()
            lines.append(f"  {src}: {cnt} images ({n_pat} patients)")

    lines.append("\n--- MIMIC-IV Clinical Data ---")
    lines.append(f"Total patients      : {len(patient_master):,}")
    lines.append(f"Feature columns     : {len(patient_master.columns)}")
    if "disease_label" in patient_master.columns:
        lines.append("\nLabel distribution (MIMIC-IV ICD labels):")
        for lbl, cnt in patient_master["disease_label"].value_counts().items():
            lines.append(f"  {lbl:<25}: {cnt}")

    lines.append("\n--- Merged Dataset ---")
    lines.append(f"Total rows (images) : {len(linked):,}")
    lines.append(f"Unique patients     : {linked['subject_id'].nunique():,}")
    lines.append(f"Unique studies      : {linked['study_id'].nunique():,}")
    lines.append(f"Total columns       : {len(linked.columns)}")

    lines.append("\nFinal label distribution (merged):")
    for i, lbl in enumerate(DISEASE_LABELS):
        n = (linked["final_label_idx"] == i).sum()
        pct = 100 * n / len(linked) if len(linked) > 0 else 0
        lines.append(f"  [{i}] {lbl:<25}: {n:>5} ({pct:.1f}%)")

    if 'cxr_source' in linked.columns:
        lines.append("\nMatched images per source:")
        for src, cnt in linked['cxr_source'].value_counts().items():
            n_pat = linked[linked['cxr_source'] == src]['subject_id'].nunique()
            lines.append(f"  {src}: {cnt} images ({n_pat} patients)")

    lines.append("\n--- Column Groups in Final Manifest ---")
    meta_cols = {
        "subject_id", "study_id", "dicom_id", "hf_split", "hf_index",
        "cxr_label", "disease_label", "disease_label_idx", "final_label_idx",
        "hadm_id", "stay_id", "image_path", "cxr_source", "base_dir",
        "admittime", "dischtime",
    }
    feature_cols = [c for c in linked.columns if c not in meta_cols]
    lines.append(f"  Meta/ID columns   : {len(meta_cols & set(linked.columns))}")
    lines.append(f"  Feature columns   : {len(feature_cols)}")

    lines.append("\n--- Sample Matched Patient IDs ---")
    sample_ids = linked["subject_id"].unique()[:10].tolist()
    lines.append(f"  {sample_ids}")

    lines.append("\n" + "=" * 70)
    report_str = "\n".join(lines)
    print(report_str)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_str, encoding="utf-8")
    logger.info(f"\nReport saved → {report_path}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Merge MIMIC-IV clinical data with MIMIC-CXR (p10+p11+p12)"
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild CXR manifest even if cached CSV exists",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print report/statistics only (no rebuild)",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print final linked manifest summary",
    )
    parser.add_argument(
        "--no-splits",
        action="store_true",
        help="Skip saving train/val/test split files",
    )
    args = parser.parse_args()

    cxr_manifest_path  = PROCESSED_DIR / "cxr_manifest_all.csv"
    linked_path        = PROCESSED_DIR / "linked_manifest.csv"
    report_path        = PROCESSED_DIR / "merge_report.txt"

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # ── Report only mode ────────────────────────────────────────────────────
    if args.report:
        if linked_path.exists():
            linked = pd.read_csv(linked_path)
            patient_master = load_patient_master()
            cxr_manifest = pd.read_csv(cxr_manifest_path) if cxr_manifest_path.exists() else pd.DataFrame()
            write_report(cxr_manifest, patient_master, linked, report_path)
        else:
            logger.error(f"linked_manifest.csv not found at {linked_path}. Run without --report first.")
        return

    # ── Summary mode ────────────────────────────────────────────────────────
    if args.summary:
        if linked_path.exists():
            linked = pd.read_csv(linked_path)
            print(f"\n=== Linked Manifest Summary ===")
            print(f"Rows            : {len(linked):,}")
            print(f"Unique patients : {linked['subject_id'].nunique():,}")
            print(f"Columns         : {len(linked.columns)}")
            print(f"\nLabel distribution:")
            if "final_label_idx" in linked.columns:
                for i, lbl in enumerate(DISEASE_LABELS):
                    n = (linked["final_label_idx"] == i).sum()
                    print(f"  [{i}] {lbl:<25}: {n}")
            if "cxr_source" in linked.columns:
                print(f"\nImages per CXR source:")
                for src, cnt in linked["cxr_source"].value_counts().items():
                    print(f"  {src}: {cnt}")
        else:
            logger.error("linked_manifest.csv not found. Run the merge first.")
        return

    # ── Build CXR manifest ─────────────────────────────────────────────────
    if not cxr_manifest_path.exists() or args.rebuild:
        cxr_manifest = build_full_cxr_manifest(save_path=cxr_manifest_path)
    else:
        logger.info(f"Loading cached CXR manifest from {cxr_manifest_path} ...")
        cxr_manifest = pd.read_csv(cxr_manifest_path)
        logger.info(f"  {len(cxr_manifest)} images  |  "
                    f"{cxr_manifest['subject_id'].nunique()} patients")

    if len(cxr_manifest) == 0:
        logger.error("CXR manifest is empty! Check that the dataset directories exist.")
        return

    # ── Load MIMIC-IV ──────────────────────────────────────────────────────
    patient_master = load_patient_master()

    # ── Merge ──────────────────────────────────────────────────────────────
    linked = merge_datasets(
        cxr_manifest=cxr_manifest,
        patient_master=patient_master,
        save_path=linked_path,
    )

    if len(linked) == 0:
        logger.error(
            "No patients matched between CXR and MIMIC-IV!\n"
            "This likely means the 100 MIMIC-IV demo patients don't overlap\n"
            "with the subject_id ranges in p10/p11/p12.\n\n"
            "Tip: The MIMIC-IV demo uses subject_ids ~10000000–19999999 (starting with 1).\n"
            "     The p11/p12 directories have IDs 11xxxxxxx and 12xxxxxxx.\n"
            "     These WILL match if the demo CSV subject_ids fall in those ranges."
        )
        return

    # ── Save splits ────────────────────────────────────────────────────────
    if not args.no_splits:
        save_splits(linked)

    # ── Write report ───────────────────────────────────────────────────────
    write_report(cxr_manifest, patient_master, linked, report_path)

    # ── Final summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("[OK] Dataset merge complete!")
    print(f"  CXR manifest : {cxr_manifest_path}")
    print(f"  Linked data  : {linked_path}")
    print(f"  Report       : {report_path}")
    print(f"\n  {len(linked)} total samples")
    print(f"  {linked['subject_id'].nunique()} unique patients")
    print(f"  {len(linked.columns)} feature columns")
    print("=" * 60)


if __name__ == "__main__":
    main()

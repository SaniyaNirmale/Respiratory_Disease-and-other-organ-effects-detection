"""
add_nih_images.py
=================
Integrates NIH ChestX-ray14 images into the MIMIC-IV dataset for patients
who do not have a matching MIMIC-CXR image.

Assignment Strategy:
- Link by SHARED DISEASE LABEL (clinically validated mapping).
- For each of the 65 unmatched MIMIC-IV patients, sample one NIH image
  with the same disease label.
- Extract only the needed images from the NIH tar files.
- Update data/processed/full_dataset.csv and re-run splits.

Mapping:
NIH Label(s)                      | Project Label
----------------------------------|------------------
Emphysema, Infiltration           | COPD
Pneumonia, Consolidation, Atelectasis | Pneumonia
Fibrosis                          | Pulmonary Fibrosis
Effusion                          | Pleural Effusion
No Finding (all zeros)            | Normal
"""

import os
import sys
import logging
import random
import tarfile
from pathlib import Path
from typing import Dict, List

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
NIH_ROOT         = DATASET_ROOT / "nih-chest-xray"
NIH_LABELS_DIR   = NIH_ROOT / "labels"
NIH_TARS_DIR     = NIH_ROOT / "datasets"
EXTRACTED_DIR    = NIH_ROOT / "extracted_images"

FULL_DATASET     = PROCESSED_DIR / "full_dataset.csv"

# ---------------------------------------------------------------------------
# Mapping NIH -> Project Labels
# ---------------------------------------------------------------------------
NIH_TO_PROJECT = {
    "Emphysema": "COPD",
    "Infiltration": "COPD",
    "Pneumonia": "Pneumonia",
    "Consolidation": "Pneumonia",
    "Atelectasis": "Pneumonia",
    "Fibrosis": "Pulmonary Fibrosis",
    "Effusion": "Pleural Effusion",
    # "Normal" is handled separately (all 0s)
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_nih_labels() -> pd.DataFrame:
    """Load and merge all NIH labels."""
    dfs = []
    for csv_file in NIH_LABELS_DIR.glob("*.csv"):
        logger.info(f"Loading NIH labels from {csv_file.name} ...")
        dfs.append(pd.read_csv(csv_file))
    
    if not dfs:
        raise FileNotFoundError(f"No NIH label CSVs found in {NIH_LABELS_DIR}")
        
    df = pd.concat(dfs, ignore_index=True)
    return df

def get_nih_pools(labels_df: pd.DataFrame) -> Dict[str, List[str]]:
    """Group NIH image indices by project label."""
    pools = {lbl: [] for lbl in DISEASE_LABELS}
    
    # Identify disease columns in NIH
    disease_cols = [c for c in labels_df.columns if c != "Image Index"]
    
    for _, row in labels_df.iterrows():
        img_idx = row["Image Index"]
        
        # Check if Normal (all 0s)
        if row[disease_cols].sum() == 0:
            pools["Normal"].append(img_idx)
            continue
            
        # Map other labels
        for nih_lbl, proj_lbl in NIH_TO_PROJECT.items():
            if row.get(nih_lbl) == 1:
                pools[proj_lbl].append(img_idx)
                
    # Remove duplicates from pools
    for lbl in pools:
        pools[lbl] = list(set(pools[lbl]))
        logger.info(f"  Pool '{lbl}': {len(pools[lbl])} images")
        
    return pools

def build_tar_index() -> Dict[str, Path]:
    """Map image_name -> tar_path."""
    logger.info("Building NIH tar index ...")
    index = {}
    tar_files = list(NIH_TARS_DIR.glob("*.tar"))
    
    for tar_path in tar_files:
        with tarfile.open(tar_path, "r") as tf:
            for member in tf.getmembers():
                if member.isfile():
                    # member.name might be 'images/00000001_000.png'
                    name = os.path.basename(member.name)
                    index[name] = tar_path
    
    logger.info(f"  Indexed {len(index)} images across {len(tar_files)} tars.")
    return index

def extract_image(image_name: str, tar_path: Path, output_dir: Path):
    """Extract a single image from a tar file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / image_name
    
    if out_path.exists():
        return out_path
        
    with tarfile.open(tar_path, "r") as tf:
        # Find the member by name
        for member in tf.getmembers():
            if os.path.basename(member.name) == image_name:
                member.name = image_name # Strip subdirectories if any
                tf.extract(member, path=output_dir)
                break
                
    return out_path

# ---------------------------------------------------------------------------
# Main Merge
# ---------------------------------------------------------------------------

def main():
    random.seed(SEED)
    np.random.seed(SEED)
    
    if not FULL_DATASET.exists():
        logger.error(f"Full dataset not found at {FULL_DATASET}. Run build_final_dataset.py first.")
        return

    logger.info("Loading current dataset ...")
    df = pd.read_csv(FULL_DATASET)
    
    unmatched_mask = (df["has_cxr"] == 0)
    n_unmatched = unmatched_mask.sum()
    
    if n_unmatched == 0:
        logger.info("All patients already have CXR images. Nothing to do.")
        return

    logger.info(f"Assigning NIH images to {n_unmatched} unmatched patients ...")
    
    # 1. Load NIH metadata
    nih_labels = load_nih_labels()
    pools      = get_nih_pools(nih_labels)
    tar_index  = build_tar_index()
    
    # 2. Assign images
    assigned_count = 0
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    
    for idx, row in df[unmatched_mask].iterrows():
        disease = row["disease_label"]
        pool = pools.get(disease, [])
        
        if not pool:
            logger.warning(f"  No NIH images found for label '{disease}'. Skipping.")
            continue
            
        # Sample one image
        img_name = random.choice(pool)
        tar_path = tar_index.get(img_name)
        
        if not tar_path:
            logger.warning(f"  Image {img_name} not found in any tar. Skipping.")
            continue
            
        # Extract
        try:
            abs_path = extract_image(img_name, tar_path, EXTRACTED_DIR)
            
            # Update row
            df.at[idx, "image_path"] = str(abs_path)
            df.at[idx, "has_cxr"]    = 1
            df.at[idx, "use_image"]  = 1
            df.at[idx, "cxr_source"] = "nih_cxr14"
            df.at[idx, "source_label"] = disease # The label we matched on
            
            assigned_count += 1
            if assigned_count % 10 == 0:
                logger.info(f"  Assigned {assigned_count}/{n_unmatched} images ...")
                
        except Exception as e:
            logger.error(f"  Failed to extract {img_name}: {e}")

    logger.info(f"Assignment complete. {assigned_count} images linked.")
    
    # 3. Normalize MIMIC-CXR source name and save updated full dataset
    df.loc[df["cxr_source"] != "nih_cxr14", "cxr_source"] = "mimic_cxr"
    df.to_csv(FULL_DATASET, index=False)
    logger.info(f"Updated full dataset saved to {FULL_DATASET}")
    
    # 4. Re-split (Stratified)
    logger.info("\nRe-splitting dataset into train/val/test ...")
    
    # Fallback to random split if stratification fails
    counts = df["disease_label"].value_counts()
    if counts.min() < 2:
        logger.warning("Falling back to random split due to small class counts.")
        train, temp = train_test_split(df, test_size=1-TRAIN_SPLIT, random_state=SEED)
        val, test   = train_test_split(temp, test_size=0.5, random_state=SEED)
    else:
        train, temp = train_test_split(df, test_size=1-TRAIN_SPLIT, random_state=SEED, stratify=df["disease_label"])
        val, test   = train_test_split(temp, test_size=0.5, random_state=SEED, stratify=temp["disease_label"])
        
    train.to_csv(SPLITS_DIR / "train.csv", index=False)
    val.to_csv(SPLITS_DIR / "val.csv", index=False)
    test.to_csv(SPLITS_DIR / "test.csv", index=False)
    
    logger.info(f"Splits saved to {SPLITS_DIR}")
    
    # 5. Final Summary
    print("\n" + "="*50)
    print("NIH INTEGRATION SUMMARY")
    print("="*50)
    print(f"Total patients         : {len(df)}")
    print(f"MIMIC-CXR images       : {(df['cxr_source']=='mimic_cxr').sum()}")
    print(f"NIH-CXR images         : {(df['cxr_source']=='nih_cxr14').sum()}")
    print(f"Patients with images   : {(df['has_cxr']==1).sum()}")
    print(f"Patients using images  : {(df['use_image']==1).sum()}")
    print("\nSplit sizes:")
    print(f"  Train: {len(train)}")
    print(f"  Val  : {len(val)}")
    print(f"  Test : {len(test)}")
    print("="*50)

if __name__ == "__main__":
    main()

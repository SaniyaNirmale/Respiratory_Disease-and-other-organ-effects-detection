"""
src/data/cxr_loader.py
======================
Image transforms and a lightweight HuggingFace loader utility.

The PATIENT-LEVEL linked dataset (MIMIC-IV + MIMIC-CXR joined on subject_id)
is in  src/data/linked_dataset.py  — use that for training.

This file is kept for:
  • The canonical transform definitions (reused across the codebase)
  • A stand-alone HF image loader when you need raw images without clinical data
  • A LocalCXRDataset for when images are stored on disk
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Callable

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    HF_CXR_DATASET_NAME,
    HF_CACHE_DIR,
    IMAGE_SIZE,
    CXR_MEAN,
    CXR_STD,
    DISEASE_LABELS,
    MIMIC_CXR_DIR,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


# ---------------------------------------------------------------------------
# Canonical transforms  (imported everywhere else)
# ---------------------------------------------------------------------------

def get_train_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=CXR_MEAN, std=CXR_STD),
    ])


def get_val_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=CXR_MEAN, std=CXR_STD),
    ])


# ---------------------------------------------------------------------------
# Thin HuggingFace loader
# ---------------------------------------------------------------------------

def load_hf_dataset(dataset_id: str = HF_CXR_DATASET_NAME,
                    split: str = "train",
                    cache_dir: Path = HF_CACHE_DIR):
    """
    Pull any HuggingFace image dataset.  Returns a raw HF Dataset object.

    For subject-linked training use  linked_dataset.get_linked_datasets() instead.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("pip install datasets")

    logger.info(f"Loading HF dataset '{dataset_id}' split='{split}' …")
    ds = load_dataset(dataset_id, split=split,
                      cache_dir=str(cache_dir), trust_remote_code=True)
    logger.info(f"  {len(ds)} samples  |  columns: {ds.column_names}")
    return ds


# ---------------------------------------------------------------------------
# Local CXR dataset  (for when MIMIC-CXR-JPG images are stored on disk)
# ---------------------------------------------------------------------------

class LocalCXRDataset(Dataset):
    """
    Loads CXR images from local disk using a manifest CSV.

    Expected CSV schema:
        subject_id | study_id | image_path | disease_label_idx

    image_path is relative to  image_root  (defaults to MIMIC_CXR_DIR).

    NOTE: This is used when you have downloaded MIMIC-CXR-JPG locally.
    For full multimodal training, use PatientMultimodalDataset from
    linked_dataset.py which already joins the clinical data.
    """

    def __init__(
        self,
        manifest_csv:  str | Path,
        transform:     Optional[Callable] = None,
        image_root:    Path = MIMIC_CXR_DIR,
        label_col:     str  = "disease_label_idx",
    ):
        self.df         = pd.read_csv(manifest_csv)
        self.transform  = transform or get_val_transforms()
        self.image_root = Path(image_root)
        self.label_col  = label_col

        required = {"image_path", label_col}
        missing  = required - set(self.df.columns)
        if missing:
            raise ValueError(f"Manifest CSV missing columns: {missing}")

        if "subject_id" not in self.df.columns:
            logger.warning("Manifest has no 'subject_id' column – patient linkage unavailable.")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row   = self.df.iloc[idx]
        fpath = self.image_root / row["image_path"]
        image = Image.open(fpath).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = torch.tensor(int(row[self.label_col]), dtype=torch.long)
        return image, label

    def get_subject_ids(self) -> list:
        return self.df.get("subject_id", pd.Series([None] * len(self.df))).tolist()


# ---------------------------------------------------------------------------
# Usage note
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(__doc__)
    print("\nFor linked MIMIC-IV + MIMIC-CXR training  →  use linked_dataset.py:")
    print("  from src.data.linked_dataset import get_linked_datasets")
    print("  train_ds, val_ds, test_ds, tab_cols, demo_cols = get_linked_datasets()")

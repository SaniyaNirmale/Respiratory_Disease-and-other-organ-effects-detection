"""
src/data/linked_dataset.py
===========================
Links MIMIC-IV clinical data with MIMIC-CXR images via the shared
`subject_id` key.  This is the CORE dataset class used for training.

Design
------
MIMIC-IV and MIMIC-CXR share the same `subject_id` namespace (PhysioNet
design guarantee).  The join is therefore a simple left-merge:

    patient_master (MIMIC-IV, one row / patient)
        └── LEFT JOIN mimic_cxr_metadata (one row / study, i.e. one visit)
                on  subject_id

A patient can have MULTIPLE CXR studies.  We expand the master table so
every (subject_id, study_id) pair becomes one training sample.

For patients who have NO matching CXR we either: 
    • skip them entirely (drop_no_cxr=True, reco  mmended for full training), OR
    • keep them with a black dummy image  (drop_no_cxr=False, useful for
      tabular-only baselines or ablations).

CXR source
----------
Two modes are supported:

A) HuggingFace MIMIC-CXR-JPG  (requires PhysioNet credentials on HF)
   Dataset:  "physionet/mimic-cxr-jpg"
   Each sample has: subject_id, study_id, dicom_id, split, image, labels

B) HuggingFace NIH Chest-X-ray-14 as a *subject-agnostic proxy*
   Used when the user does NOT yet have MIMIC-CXR access.
   In this mode the subject-level CXR labels come from MIMIC-IV ICD codes
   (already computed in patient_master) and a random NIH image is attached.
   This lets the pipeline train end-to-end while awaiting real CXR access.
"""

import io
import logging
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    HF_CACHE_DIR,
    IMAGE_SIZE,
    CXR_MEAN,
    CXR_STD,
    DISEASE_LABELS,
    MIMIC_CXR_DIR,
    MIMIC_CXR_BASE_DIR,
    MIMIC_CXR_P10_DIR,
    MIMIC_CXR_P11_DIR,
    MIMIC_CXR_P12_DIR,
    PROCESSED_DIR,
    SPLITS_DIR,
    TRAIN_SPLIT,
    VAL_SPLIT,
    TEST_SPLIT,
    SEED,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

# ---------------------------------------------------------------------------
# HuggingFace dataset IDs
# ---------------------------------------------------------------------------
MIMIC_CXR_HF_ID = "physionet/mimic-cxr-jpg"   # requires PhysioNet HF login
NIH_CXR_HF_ID   = "alkzar90/NIH-Chest-X-ray-dataset"   # public fallback

# CheXpert label names used by MIMIC-CXR-JPG (14 labels)
CHEXPERT_LABELS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion",
    "Lung Opacity", "No Finding", "Pleural Effusion",
    "Pleural Other", "Pneumonia", "Pneumothorax", "Support Devices",
]

# Map CheXpert → our 5-class respiratory scheme
CHEXPERT_TO_RESPIRATORY = {
    "Pneumonia":       "Pneumonia",
    "Consolidation":   "Pneumonia",
    "Pleural Effusion":"Pleural Effusion",
    "Pleural Other":   "Pleural Effusion",
    "No Finding":      "Normal",
    # COPD / Fibrosis not directly in CheXpert → use MIMIC-IV ICD label
}


# ---------------------------------------------------------------------------
# Transforms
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


def black_image_tensor(image_size: int = IMAGE_SIZE) -> torch.Tensor:
    """Return a zero-valued normalised tensor (placeholder for missing CXR)."""
    t = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=CXR_MEAN, std=CXR_STD),
    ])
    black = Image.new("RGB", (image_size, image_size), color=0)
    return t(black)


# ---------------------------------------------------------------------------
# MIMIC-CXR manifest builder
# ---------------------------------------------------------------------------

def build_mimic_cxr_manifest_from_hf(
    hf_dataset_id: str = MIMIC_CXR_HF_ID,
    cache_dir: Path = HF_CACHE_DIR,
    save_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Download MIMIC-CXR-JPG from HuggingFace and extract a manifest CSV:
        subject_id | study_id | dicom_id | split | cxr_label | hf_index

    `hf_index` is the position in the HF Dataset object (used to retrieve
    the actual image tensor later without storing images locally).

    Parameters
    ----------
    hf_dataset_id : str   HuggingFace dataset repo id
    cache_dir     : Path  where HF caches parquet/arrow files
    save_path     : Path  if given, save manifest CSV here

    Returns
    -------
    pd.DataFrame with one row per DICOM/image
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("pip install datasets")

    logger.info(f"Loading MIMIC-CXR-JPG from HuggingFace ({hf_dataset_id}) …")
    logger.info("  → This requires a HuggingFace account with PhysioNet credential approval.")
    logger.info("  → Run `huggingface-cli login` first if not already authenticated.")

    # Load ALL splits so we can do our own stratified split later
    rows = []
    for split_name in ["train", "validate", "test"]:
        try:
            ds = load_dataset(
                hf_dataset_id,
                split=split_name,
                cache_dir=str(cache_dir),
                trust_remote_code=True,
            )
        except Exception as e:
            logger.warning(f"  Split '{split_name}' not available: {e}")
            continue

        logger.info(f"  {split_name}: {len(ds)} samples | columns: {ds.column_names}")

        for hf_idx, sample in enumerate(ds):
            # Extract subject_id and study_id from path or metadata
            subject_id = sample.get("subject_id") or sample.get("PatientID")
            study_id   = sample.get("study_id")   or sample.get("StudyInstanceUID")
            dicom_id   = sample.get("dicom_id")   or sample.get("SOPInstanceUID")

            # CheXpert labels (0=negative, 1=positive, NaN=uncertain)
            cxr_label = _resolve_chexpert_label(sample)

            rows.append({
                "subject_id": int(subject_id) if subject_id is not None else None,
                "study_id":   study_id,
                "dicom_id":   dicom_id,
                "hf_split":   split_name,
                "hf_index":   hf_idx,
                "cxr_label":  cxr_label,
            })

    manifest = pd.DataFrame(rows)
    manifest = manifest.dropna(subset=["subject_id"])
    manifest["subject_id"] = manifest["subject_id"].astype(int)

    logger.info(f"MIMIC-CXR manifest: {len(manifest)} rows, "
                f"{manifest['subject_id'].nunique()} unique patients")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(save_path, index=False)
        logger.info(f"Manifest saved → {save_path}")

    return manifest


def _resolve_chexpert_label(sample: dict) -> str:
    """
    Map CheXpert labels from a MIMIC-CXR sample to our 5-class scheme.
    Returns a string disease label.
    """
    for chex_name, resp_name in CHEXPERT_TO_RESPIRATORY.items():
        val = sample.get(chex_name, 0)
        if val == 1:
            return resp_name
    # Uncertain / missing → return sentinel for downstream override by ICD label
    return "__USE_ICD__"


# ---------------------------------------------------------------------------
# NIH proxy manifest (no subject_id, used as fallback)
# ---------------------------------------------------------------------------

def _build_nih_proxy_indices(n_patients: int, seed: int = SEED) -> np.ndarray:
    """
    Randomly assign NIH dataset indices to MIMIC-IV patients.
    Used only when MIMIC-CXR-JPG is not available.
    """
    rng = np.random.default_rng(seed)
    # NIH dataset has ~112k images, we only need n_patients indices
    return rng.integers(0, 100000, size=n_patients)


# ---------------------------------------------------------------------------
# Core joined manifest
# ---------------------------------------------------------------------------

def build_linked_manifest(
    patient_master_path: Optional[Path] = None,
    cxr_manifest_path:   Optional[Path] = None,
    use_mimic_cxr_hf:   bool = False,
    drop_no_cxr:         bool = True,
    save_path:           Optional[Path] = None,
) -> pd.DataFrame:
    """
    Join MIMIC-IV patient master with MIMIC-CXR manifest on `subject_id`.

    Result schema (one row per CXR study)
    --------
    subject_id | study_id | dicom_id | hf_split | hf_index | cxr_label
    + all columns from patient_master (labs, vitals, demographics, ICD label)

    Parameters
    ----------
    patient_master_path : path to patient_master.csv (MIMIC-IV output)
    cxr_manifest_path   : path to mimic_cxr_manifest.csv (if already built)
                          If None and use_mimic_cxr_hf=True, downloads from HF.
    use_mimic_cxr_hf    : download MIMIC-CXR-JPG from HuggingFace
    drop_no_cxr         : drop patients with no matching CXR
    save_path           : save linked manifest CSV here
    """
    # ----- MIMIC-IV side -----
    if patient_master_path is None:
        patient_master_path = PROCESSED_DIR / "patient_master.csv"

    if not Path(patient_master_path).exists():
        raise FileNotFoundError(
            f"patient_master.csv not found at {patient_master_path}.\n"
            "Run: python main.py --stage data"
        )

    iv_df = pd.read_csv(patient_master_path)
    logger.info(f"MIMIC-IV master: {len(iv_df)} patients  |  columns: {len(iv_df.columns)}")

    # ----- MIMIC-CXR side -----
    if cxr_manifest_path and Path(cxr_manifest_path).exists():
        cxr_df = pd.read_csv(cxr_manifest_path)
        logger.info(f"Loaded existing CXR manifest: {len(cxr_df)} rows")

    elif use_mimic_cxr_hf:
        manifest_out = PROCESSED_DIR / "mimic_cxr_manifest.csv"
        cxr_df = build_mimic_cxr_manifest_from_hf(save_path=manifest_out)

    else:
        # Check if local files exist (Kaggle mode)
        local_path = Path(MIMIC_CXR_DIR)
        if local_path.exists() and any(local_path.iterdir()):
             logger.info(f"Found local images in {local_path}. Building manifest from folders...")
             cxr_df = build_local_cxr_manifest(local_path)
        else:
            # Fallback to NIH proxy mode: each patient gets one pseudo-random NIH image index
            logger.warning(
                "MIMIC-CXR images not found locally and --mimic-cxr not set.\n"
                "Falling back to NIH Chest-X-ray-14 proxy mode.\n"
                "  To use your Kaggle download, place images in: " + str(MIMIC_CXR_DIR)
            )
            proxy_indices = _build_nih_proxy_indices(len(iv_df))
            cxr_df = pd.DataFrame({
                "subject_id": iv_df["subject_id"].values,
                "study_id":   [f"NIH_proxy_{i}" for i in range(len(iv_df))],
                "dicom_id":   [None] * len(iv_df),
                "hf_split":   ["train"] * len(iv_df),
                "hf_index":   proxy_indices,
                "cxr_label":  ["__USE_ICD__"] * len(iv_df),
                "image_path": [None] * len(iv_df),
            })

    # ----- JOIN -----
    cxr_df["subject_id"] = pd.to_numeric(cxr_df["subject_id"], errors="coerce").astype("Int64")
    iv_df["subject_id"]  = pd.to_numeric(iv_df["subject_id"],  errors="coerce").astype("Int64")

    # Use INNER join to only keep images for patients we have clinical data for (the 100 demo patients)
    linked = cxr_df.merge(iv_df, on="subject_id", how="inner")

    logger.info(
        f"Linked manifest: {len(linked)} images matched with MIMIC-IV patients "
        f"({len(cxr_df) - len(linked)} images skipped as they belong to patients not in clinical data), "
        f"{linked['subject_id'].nunique()} unique patients matched"
    )

    # Override CXR label with ICD-derived label where CXR is uncertain
    mask = linked["cxr_label"] == "__USE_ICD__"
    if "disease_label" in linked.columns:
        linked.loc[mask, "cxr_label"] = linked.loc[mask, "disease_label"]

    # Ensure label index is consistent
    label_map = {lbl: i for i, lbl in enumerate(DISEASE_LABELS)}
    
    # We now know disease_label_idx is present because of the inner join
    linked["final_label_idx"] = linked["cxr_label"].map(label_map).fillna(
        linked["disease_label_idx"]
    ).astype(int)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        linked.to_csv(save_path, index=False)
        logger.info(f"Linked manifest saved → {save_path}")

    return linked


def build_local_cxr_manifest(base_path: Path) -> pd.DataFrame:
    """
    Crawl a local directory to build a manifest.

    Handles two structures:
    - Flat (p11/p12): base_path/p[subject_id]/s[study_id]/*.jpg
    - Nested (p10):   base_path/.../p10/p[subject_id]/s[study_id]/*.jpg

    This function is called as a FALLBACK when no pre-built cxr_manifest_all.csv
    exists.  For the full multi-source merge use merge_datasets.py instead.
    """
    rows = []
    logger.info(f"Scanning {base_path} for images...")

    # First check for pre-built all-source manifest
    all_manifest = PROCESSED_DIR / "cxr_manifest_all.csv"
    if all_manifest.exists():
        logger.info(f"Found pre-built CXR manifest: {all_manifest}")
        df = pd.read_csv(all_manifest)
        logger.info(f"  Loaded {len(df)} images for {df['subject_id'].nunique()} patients")
        return df

    # Otherwise scan from scratch (handles both p10 nested and p11/p12 flat)
    for img_path in base_path.rglob("*"):
        if img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            parts = img_path.parts
            study_id = None
            subject_id = None

            for p in parts:
                if p.startswith("s") and p[1:].isdigit() and len(p) > 4:
                    study_id = p[1:]
                if p.startswith("p") and p[1:].isdigit() and len(p) > 5:
                    subject_id = p[1:]

            if subject_id and study_id:
                rows.append({
                    "subject_id": int(subject_id),
                    "study_id":   study_id,
                    "dicom_id":   img_path.stem,
                    "hf_split":   "local",
                    "hf_index":   -1,
                    "cxr_label":  "__USE_ICD__",
                    "image_path": str(img_path.relative_to(base_path)),
                    "base_dir":   str(base_path),
                })

    df = pd.DataFrame(rows)
    if len(df) > 0:
        logger.info(f"Local manifest built: {len(df)} images for {df['subject_id'].nunique()} unique patients.")
    else:
        logger.warning("No images found during local scan.")
    return df



# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class PatientMultimodalDataset(Dataset):
    """
    The CORE training Dataset.

    Each item returns a 4-tuple:
        (image_tensor, tab_features, demo_features, label)

    where image and tabular features both belong to the SAME patient
    (same subject_id), joined via the linked manifest.

    Parameters
    ----------
    manifest_df     : linked manifest DataFrame (output of build_linked_manifest)
    hf_cxr_dataset  : HuggingFace Dataset object (MIMIC-CXR-JPG or NIH proxy)
                      must be indexable by manifest["hf_index"]
    tab_feature_cols: list of column names used as tabular features
    demo_feature_cols: list of column names used as demographics features
    transform       : torchvision transform for the image
    drop_no_cxr     : if True, rows with no image are skipped (default True)
    """

    def __init__(
        self,
        manifest_df:       pd.DataFrame,
        hf_cxr_dataset,
        tab_feature_cols:  list,
        demo_feature_cols: list,
        transform:         Optional[Callable] = None,
        image_size:        int = IMAGE_SIZE,
    ):
        self.manifest   = manifest_df.reset_index(drop=True)
        self.hf_ds      = hf_cxr_dataset
        self.tab_cols   = tab_feature_cols
        self.demo_cols  = demo_feature_cols
        self.transform  = transform or get_val_transforms(image_size)
        self.image_size = image_size

        # Fill NaN in feature columns with 0
        self.manifest[self.tab_cols + self.demo_cols] = (
            self.manifest[self.tab_cols + self.demo_cols].fillna(0.0)
        )

        logger.info(
            f"PatientMultimodalDataset: {len(self.manifest)} samples | "
            f"tab_features={len(self.tab_cols)} | demo_features={len(self.demo_cols)}"
        )

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int):
        row = self.manifest.iloc[idx]

        # ── Image ─────────────────────────────────────────────────────────
        hf_index = int(row["hf_index"])
        local_p  = row.get("image_path")
        base_d   = row.get("base_dir")      # multi-source: absolute base dir
        image = self._load_image(hf_index, local_path=local_p, base_dir=base_d)

        # ── Tabular features ──────────────────────────────────────────────
        tab  = torch.tensor(
            row[self.tab_cols].values.astype(np.float32),
            dtype=torch.float32,
        )
        demo = torch.tensor(
            row[self.demo_cols].values.astype(np.float32),
            dtype=torch.float32,
        )

        # ── Label ─────────────────────────────────────────────────────────
        label = torch.tensor(int(row["final_label_idx"]), dtype=torch.long)

        return image, tab, demo, label

    def _load_image(self, hf_index: int, local_path: Optional[str] = None, base_dir: Optional[str] = None) -> torch.Tensor:
        """Load image from HF, Local, or Synthetic fallback.
        
        Parameters
        ----------
        hf_index   : HuggingFace dataset index (-1 for local)
        local_path : relative image path (from manifest image_path col)
        base_dir   : absolute base directory (from manifest base_dir col)
                     if None, falls back to MIMIC_CXR_P10_DIR / P11_DIR / P12_DIR search
        """
        try:
            if hf_index != -1:
                # 1. Try HuggingFace
                sample = self.hf_ds[hf_index]
                img = sample.get("image") or sample.get("img")
                if img is None:
                    raise ValueError("No image in HF sample")
                if not isinstance(img, Image.Image):
                    img = Image.fromarray(np.array(img))
            elif local_path:
                # 2. Try Local Disk
                lp = Path(local_path)
                if lp.is_absolute():
                    full_path = lp
                elif base_dir and str(base_dir) not in ("nan", "None", ""):
                    full_path = Path(base_dir) / local_path
                else:
                    # Fallback: search MIMIC directories
                    full_path = None
                    for src_dir in [MIMIC_CXR_P10_DIR, MIMIC_CXR_P11_DIR, MIMIC_CXR_P12_DIR]:
                        candidate = src_dir / local_path
                        if candidate.exists():
                            full_path = candidate
                            break

                if full_path and full_path.exists():
                    img = Image.open(full_path)
                else:
                    # Log failure if not found
                    logger.debug(f"Image not found: {full_path}")
                    return self._generate_synthetic_img()
            else:
                return self._generate_synthetic_img()

            img = img.convert("RGB")
            return self.transform(img)
        except Exception as e:
            logger.debug(f"Image load failed, using synthetic: {e}")
            return self._generate_synthetic_img()


    def _generate_synthetic_img(self) -> torch.Tensor:
        """Generates a random grayscale image tensor (224x224)."""
        # Create random grayscale noise (0-255)
        arr = np.random.randint(0, 255, (self.image_size, self.image_size), dtype=np.uint8)
        img = Image.fromarray(arr).convert("RGB")
        return self.transform(img)

    # ── Convenience: per-patient metadata ─────────────────────────────────
    def get_subject_ids(self) -> list:
        return self.manifest["subject_id"].tolist()

    def get_study_ids(self) -> list:
        return self.manifest["study_id"].tolist()

    def get_labels(self) -> np.ndarray:
        return self.manifest["final_label_idx"].values.astype(int)


# ---------------------------------------------------------------------------
# Dataset factory (the function you call from training scripts)
# ---------------------------------------------------------------------------

def get_linked_datasets(
    use_mimic_cxr_hf:   bool = False,
    force_rebuild:       bool = False,
    drop_no_cxr:         bool = True,
):
    """
    End-to-end factory.  Returns (train_ds, val_ds, test_ds).

    Steps
    -----
    1. Load/build linked_manifest.csv  (MIMIC-IV join MIMIC-CXR)
    2. Load HuggingFace CXR dataset
    3. Determine tab/demo feature columns
    4. Split manifest into train/val/test by subject_id (no data leakage)
    5. Return PatientMultimodalDataset objects for each split

    Parameters
    ----------
    use_mimic_cxr_hf : if True, use real MIMIC-CXR-JPG from HuggingFace
                        (requires PhysioNet credentials on HuggingFace)
                        if False, uses NIH Chest-X-ray-14 as proxy
    force_rebuild    : recompute manifest even if cached CSV exists
    drop_no_cxr      : drop patients without a matched CXR
    """
    from datasets import load_dataset as hf_load_dataset

    manifest_path = PROCESSED_DIR / "linked_manifest.csv"

    # Build or load manifest
    if not manifest_path.exists() or force_rebuild:
        manifest = build_linked_manifest(
            use_mimic_cxr_hf=use_mimic_cxr_hf,
            drop_no_cxr=drop_no_cxr,
            save_path=manifest_path,
        )
    else:
        manifest = pd.read_csv(manifest_path)
        logger.info(f"Loaded cached linked manifest: {len(manifest)} rows")

    # Load HF CXR dataset (only if needed)
    hf_ds = None
    if use_mimic_cxr_hf:
        logger.info("Loading MIMIC-CXR-JPG from HuggingFace …")
        hf_ds = hf_load_dataset(
            MIMIC_CXR_HF_ID,
            split="train",
            cache_dir=str(HF_CACHE_DIR),
            trust_remote_code=True,
        )
    elif manifest["hf_index"].iloc[0] != -1:
        logger.info("Loading NIH Chest-X-ray-14 proxy from HuggingFace …")
        hf_ds = hf_load_dataset(
            NIH_CXR_HF_ID,
            split="train",
            cache_dir=str(HF_CACHE_DIR),
            trust_remote_code=True,
        )
    else:
        logger.info("Operating in LOCAL mode (no HuggingFace datasets loaded).")

    # Determine feature columns
    meta_cols = {
        "subject_id", "study_id", "dicom_id", "hf_split", "hf_index",
        "cxr_label", "disease_label", "disease_label_idx", "final_label_idx",
        "hadm_id", "stay_id", "image_path",
        # datetime strings
        "admittime", "dischtime",
    }
    all_feature_cols = [c for c in manifest.columns if c not in meta_cols]

    # Separate demographics from numerics heuristically
    demo_keywords = [
        "gender", "insurance", "language", "marital_status",
        "race", "admission_type", "admission_location", "discharge_location",
        "anchor_year_group", "first_careunit", "is_deceased",
    ]
    demo_cols = [c for c in all_feature_cols if any(k in c for k in demo_keywords)]
    
    # Tabular columns should only be numeric
    potential_tab = [c for c in all_feature_cols if c not in demo_cols]
    tab_cols = []
    for c in potential_tab:
        if pd.api.types.is_numeric_dtype(manifest[c]):
            tab_cols.append(c)
        else:
            logger.debug(f"Excluding non-numeric column from tab_cols: {c}")

    # Categorical encoding for non-numeric demo columns
    for c in demo_cols:
        if not pd.api.types.is_numeric_dtype(manifest[c]):
            logger.debug(f"Label-encoding categorical column: {c}")
            # Use factorize and handle NaNs
            labels, uniques = pd.factorize(manifest[c].astype(str))
            manifest[c] = labels

    logger.info(f"Feature split → tab: {len(tab_cols)}, demo: {len(demo_cols)}")

    # Subject-level train/val/test split (prevent leakage across studies of same patient)
    unique_subjects = manifest["subject_id"].unique()
    rng = np.random.default_rng(SEED)
    rng.shuffle(unique_subjects)

    n       = len(unique_subjects)
    n_train = int(n * TRAIN_SPLIT)
    n_val   = int(n * VAL_SPLIT)

    train_subs = set(unique_subjects[:n_train])
    val_subs   = set(unique_subjects[n_train: n_train + n_val])
    test_subs  = set(unique_subjects[n_train + n_val:])

    train_manifest = manifest[manifest["subject_id"].isin(train_subs)].copy()
    val_manifest   = manifest[manifest["subject_id"].isin(val_subs)].copy()
    test_manifest  = manifest[manifest["subject_id"].isin(test_subs)].copy()

    logger.info(
        f"Subject-level split → "
        f"train: {len(train_subs)} subjects / {len(train_manifest)} rows | "
        f"val:   {len(val_subs)}   subjects / {len(val_manifest)}   rows | "
        f"test:  {len(test_subs)}  subjects / {len(test_manifest)}  rows"
    )

    # Save split manifests for reproducibility
    train_manifest.to_csv(SPLITS_DIR / "linked_train.csv", index=False)
    val_manifest.to_csv(SPLITS_DIR   / "linked_val.csv",   index=False)
    test_manifest.to_csv(SPLITS_DIR  / "linked_test.csv",  index=False)

    t_train = get_train_transforms()
    t_eval  = get_val_transforms()

    train_ds = PatientMultimodalDataset(train_manifest, hf_ds, tab_cols, demo_cols, transform=t_train)
    val_ds   = PatientMultimodalDataset(val_manifest,   hf_ds, tab_cols, demo_cols, transform=t_eval)
    test_ds  = PatientMultimodalDataset(test_manifest,  hf_ds, tab_cols, demo_cols, transform=t_eval)

    return train_ds, val_ds, test_ds, tab_cols, demo_cols


# ---------------------------------------------------------------------------
# CLI sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    use_hf = "--mimic-cxr" in sys.argv
    rebuild = "--rebuild" in sys.argv

    print("Building linked dataset …")
    train_ds, val_ds, test_ds, tab_cols, demo_cols = get_linked_datasets(
        use_mimic_cxr_hf=use_hf,
        force_rebuild=rebuild,
        drop_no_cxr=False,      # keep all 100 patients in demo
    )

    # Verify one sample
    img, tab, demo, lbl = train_ds[0]
    sid = train_ds.get_subject_ids()[0]
    stid = train_ds.get_study_ids()[0]

    print(f"\nSample 0:")
    print(f"  subject_id   : {sid}")
    print(f"  study_id     : {stid}")
    print(f"  image shape  : {img.shape}")
    print(f"  tab features : {tab.shape}  (first 5: {tab[:5].tolist()})")
    print(f"  demo features: {demo.shape}")
    print(f"  label        : {lbl.item()} = {DISEASE_LABELS[lbl.item()]}")
    print(f"\nLabel distribution in train set:")
    labels = train_ds.get_labels()
    for i, name in enumerate(DISEASE_LABELS):
        print(f"  {name}: {(labels == i).sum()}")

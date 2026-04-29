"""
config.py  –  Central configuration for the Respiratory Disease Classification Project
======================================================================================
All hyper-parameters, paths and labels are defined here so that every other
module can simply do `from config import cfg` (or individual constants).
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT   = Path(__file__).resolve().parent
DATA_DIR       = PROJECT_ROOT / "data"
RAW_DIR        = DATA_DIR / "raw"
PROCESSED_DIR  = DATA_DIR / "processed"
SPLITS_DIR     = DATA_DIR / "splits"

# MIMIC-IV raw source (demo CSV files live here after copying)
MIMIC_IV_DIR   = RAW_DIR / "mimic_iv"

# MIMIC-IV demo source  (original gzipped CSVs from PhysioNet demo 2.2)
# Dataset Paths (Pointed to your Dataset folder)
DATASET_ROOT    = PROJECT_ROOT / "Dataset"
MIMIC_IV_DEMO_DIR = DATASET_ROOT / "mimic-iv-clinical-database-demo-2.2"
MIMIC_IV_HOSP_DIR = MIMIC_IV_DEMO_DIR / "hosp"
MIMIC_IV_ICU_DIR  = MIMIC_IV_DEMO_DIR / "icu"

# Image Data Paths – Base directory for all CXR data (p10, p11, p12)
MIMIC_CXR_BASE_DIR = DATASET_ROOT / "mimic-cxr-dataset"

# Individual source directories
# p10 has a deep nested structure from the Kaggle extraction
MIMIC_CXR_P10_DIR = MIMIC_CXR_BASE_DIR / "p10" / "content" / "mimic-cxr-p10" / "official_data_iccv_final" / "files" / "p10"
# p11 and p12 have a direct structure: p11/p[subject_id]/s[study_id]/*.jpg
MIMIC_CXR_P11_DIR = MIMIC_CXR_BASE_DIR / "p11"
MIMIC_CXR_P12_DIR = MIMIC_CXR_BASE_DIR / "p12"

# Default CXR dir (used by legacy loaders – points to base)
MIMIC_CXR_DIR  = MIMIC_CXR_BASE_DIR
LOCAL_CXR_PATH = MIMIC_CXR_DIR

# Outputs
OUTPUTS_DIR    = PROJECT_ROOT / "outputs"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
RESULTS_DIR    = OUTPUTS_DIR / "results"
FIGURES_DIR    = OUTPUTS_DIR / "figures"

# ---------------------------------------------------------------------------
# HuggingFace / CXR dataset settings
# ---------------------------------------------------------------------------
HF_CXR_DATASET_NAME = "alkzar90/NIH-Chest-X-ray-dataset"   # public proxy dataset
# If you have access to the official MIMIC-CXR-JPG on HF, replace above with:
# "physionet/mimic-cxr-jpg"
HF_CACHE_DIR = PROJECT_ROOT / "data" / "hf_cache"

# ---------------------------------------------------------------------------
# Image settings
# ---------------------------------------------------------------------------
IMAGE_SIZE       = 224          # pixels (H × W fed to vision backbone)
IMAGE_CHANNELS   = 3            # convert grayscale CXR → 3-ch for pretrained nets

# CXR normalisation (ImageNet stats – used when fine-tuning pretrained models)
CXR_MEAN = [0.485, 0.456, 0.406]
CXR_STD  = [0.229, 0.224, 0.225]

# ---------------------------------------------------------------------------
# Model / Embedding dimensions
# ---------------------------------------------------------------------------
EMBEDDING_DIM      = 256    # shared projection dim for the image tower
TABULAR_EMBEDDING  = 128    # output dim of tabular (lab/vitals) encoder
DEMO_EMBEDDING     = 64     # output dim of demographics encoder
FUSION_DIM         = 512    # joint embedding dim after multimodal fusion

# ---------------------------------------------------------------------------
# Disease / Target labels
# ---------------------------------------------------------------------------
NUM_DISEASE_CLASSES = 5

DISEASE_LABELS = [
    "COPD",
    "Pneumonia",
    "Pulmonary Fibrosis",
    "Pleural Effusion",
    "Normal",
]

SEVERITY_LABELS = ["Mild", "Moderate", "Severe"]

ORGAN_LABELS = ["Lung", "Heart", "Kidney", "Liver"]

# ICD-9 / ICD-10 code mapping to disease classes (used during label extraction)
DISEASE_ICD_CODES = {
    "COPD": [
        # ICD-9
        "4910", "4911", "4912", "4918", "4919",
        "4920", "4928", "4940", "4941", "496",
        # ICD-10
        "J41", "J42", "J43", "J44", "J45", "J47",
    ],
    "Pneumonia": [
        # ICD-9
        "480", "481", "482", "483", "484", "485", "486", "487", "488",
        # ICD-10
        "J09", "J10", "J11", "J12", "J13", "J14", "J15", "J16", "J17", "J18",
    ],
    "Pulmonary Fibrosis": [
        # ICD-9
        "5163", "5160", "5161", "5162", "5164", "5168", "5169",
        # ICD-10
        "J84", "J841", "J8410", "J8417",
    ],
    "Pleural Effusion": [
        # ICD-9
        "5110", "5119", "5111",
        # ICD-10
        "J90", "J91", "J918",
    ],
}

# ---------------------------------------------------------------------------
# Lab-item IDs (MIMIC-IV itemid) used as tabular features
# ---------------------------------------------------------------------------
# Arterial Blood Gas
ABG_ITEM_IDS = {
    "pH":   50820,
    "PaCO2": 50818,
    "PaO2":  50821,
    "FiO2":  50816,
    "BaseExcess": 50802,
    "Bicarbonate": 50803,
    "Lactate": 50813,
}
# Complete Blood Count
CBC_ITEM_IDS = {
    "WBC":        51301,
    "Hemoglobin": 51222,
    "Hematocrit": 51221,
    "Platelets":  51265,
    "RBC":        51279,
}
# Basic Metabolic Panel
BMP_ITEM_IDS = {
    "Glucose":    50931,
    "BUN":        51006,
    "Creatinine": 50912,
    "Sodium":     50983,
    "Potassium":  50971,
    "Chloride":   50902,
    "Bicarbonate_serum": 50882,
}
# Inflammatory / cardiac markers
MARKER_ITEM_IDS = {
    "CRP":       51652,
    "Troponin_T": 227429,
    "Procalcitonin": 51516,
}
# Vitals from ICU charted events (d_items itemid)
VITAL_ITEM_IDS = {
    "HeartRate":         220045,
    "SysBP":             220179,
    "DiasBP":            220180,
    "MeanBP":            220052,
    "RespRate":          220210,
    "TempC":             223762,
    "SpO2":              220277,
    "GCS_Total":         223900,
    "FiO2_ventilator":   223835,
    "PEEP":              220339,
    "TidalVolume":       224685,
    "MinuteVolume":      224687,
}

# Aggregation strategy for time-series lab / vital features
AGGREGATION_FUNCTIONS = ["mean", "min", "max", "std", "last"]

# ---------------------------------------------------------------------------
# Demographics / Admission features
# ---------------------------------------------------------------------------
DEMOGRAPHIC_FEATURES = [
    "gender",
    "anchor_age",
    "insurance",
    "language",
    "marital_status",
    "race",
    "admission_type",
    "admission_location",
]

# ---------------------------------------------------------------------------
# Training hyper-parameters
# ---------------------------------------------------------------------------
BATCH_SIZE    = 16
EPOCHS        = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY  = 1e-5
SCHEDULER     = "cosine"       # options: "cosine" | "step" | "plateau"
WARMUP_EPOCHS = 5

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------------
# Dataset splits
# ---------------------------------------------------------------------------
TRAIN_SPLIT = 0.70
VAL_SPLIT   = 0.15
TEST_SPLIT  = 0.15

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Explainability
# ---------------------------------------------------------------------------
GRADCAM_TARGET_LAYER = "layer4"   # ResNet / DenseNet last conv block
SHAP_BACKGROUND_SAMPLES = 100

# ---------------------------------------------------------------------------
# Deployment
# ---------------------------------------------------------------------------
API_HOST = "0.0.0.0"
API_PORT = 8000
MODEL_CHECKPOINT = CHECKPOINTS_DIR / "best_model.pth"

# ---------------------------------------------------------------------------
# Convenience: expose everything as a dict (optional)
# ---------------------------------------------------------------------------
cfg = {k: v for k, v in globals().items() if not k.startswith("_")}


if __name__ == "__main__":
    print("=== Respiratory Project Config ===")
    print(f"  PROJECT_ROOT : {PROJECT_ROOT}")
    print(f"  DEVICE       : {DEVICE}")
    print(f"  Disease labels : {DISEASE_LABELS}")
    print(f"  Severity labels: {SEVERITY_LABELS}")
    print(f"  Organ labels   : {ORGAN_LABELS}")
    print(f"  Image size     : {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"  Batch size     : {BATCH_SIZE}")
    print(f"  Epochs         : {EPOCHS}")
    print(f"  LR             : {LEARNING_RATE}")
    print(f"  Seed           : {SEED}")

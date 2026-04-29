"""
src/data/mimic_loader.py
========================
Loads and merges the required MIMIC-IV demo tables into a single
patient-level DataFrame ready for feature engineering.

Tables used
-----------
hosp/
    patients.csv.gz         → demographics (gender, anchor_age, dod)
    admissions.csv.gz       → admission context (type, insurance, race …)
    diagnoses_icd.csv.gz    → ICD diagnosis codes → disease labels
    labevents.csv.gz        → lab results (ABG, CBC, BMP, markers)
    omr.csv.gz              → height / weight / BMI
icu/
    icustays.csv.gz         → ICU stay metadata (LOS)
    chartevents.csv.gz      → vital signs & ventilator parameters
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# Allow running this file directly
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    MIMIC_IV_HOSP_DIR,
    MIMIC_IV_ICU_DIR,
    ABG_ITEM_IDS,
    CBC_ITEM_IDS,
    BMP_ITEM_IDS,
    MARKER_ITEM_IDS,
    VITAL_ITEM_IDS,
    DISEASE_ICD_CODES,
    DISEASE_LABELS,
    DEMOGRAPHIC_FEATURES,
    AGGREGATION_FUNCTIONS,
    SEED,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


# ---------------------------------------------------------------------------
# 1. Load raw tables
# ---------------------------------------------------------------------------

def _read(subdir: Path, filename: str) -> pd.DataFrame:
    path = subdir / filename
    if not path.exists():
        raise FileNotFoundError(f"Expected file not found: {path}")
    logger.info(f"Reading {filename} …")
    return pd.read_csv(path, low_memory=False)


def load_patients() -> pd.DataFrame:
    df = _read(MIMIC_IV_HOSP_DIR, "patients.csv.gz")
    df = df[["subject_id", "gender", "anchor_age", "anchor_year_group", "dod"]]
    df["is_deceased"] = df["dod"].notna().astype(int)
    return df.drop(columns=["dod"])


def load_admissions() -> pd.DataFrame:
    df = _read(MIMIC_IV_HOSP_DIR, "admissions.csv.gz")
    keep = [
        "subject_id", "hadm_id", "admittime", "dischtime",
        "admission_type", "admission_location", "discharge_location",
        "insurance", "language", "marital_status", "race",
        "hospital_expire_flag",
    ]
    df = df[keep]
    df["admittime"]  = pd.to_datetime(df["admittime"])
    df["dischtime"]  = pd.to_datetime(df["dischtime"])
    df["los_days"]   = (df["dischtime"] - df["admittime"]).dt.total_seconds() / 86400
    # Keep last admission per subject
    df = df.sort_values("admittime").groupby("subject_id").last().reset_index()
    return df


def load_diagnoses() -> pd.DataFrame:
    df = _read(MIMIC_IV_HOSP_DIR, "diagnoses_icd.csv.gz")
    return df[["subject_id", "hadm_id", "icd_code", "icd_version"]]


def load_labevents() -> pd.DataFrame:
    df = _read(MIMIC_IV_HOSP_DIR, "labevents.csv.gz")
    return df[["subject_id", "hadm_id", "itemid", "charttime", "valuenum"]]


def load_omr() -> pd.DataFrame:
    """Outpatient Medical Records – height, weight, BMI, BP."""
    df = _read(MIMIC_IV_HOSP_DIR, "omr.csv.gz")
    pivot = df.pivot_table(
        index="subject_id",
        columns="result_name",
        values="result_value",
        aggfunc="last",
    )
    pivot.columns = [c.strip().lower().replace(" ", "_") for c in pivot.columns]
    pivot = pivot.reset_index()
    for col in ["height_(inches)", "weight_(lbs)", "bmi"]:
        if col in pivot.columns:
            pivot[col] = pd.to_numeric(pivot[col], errors="coerce")
    return pivot


def load_icustays() -> pd.DataFrame:
    df = _read(MIMIC_IV_ICU_DIR, "icustays.csv.gz")
    return df[["subject_id", "hadm_id", "stay_id", "first_careunit", "los"]]


def load_chartevents(vital_ids: dict | None = None) -> pd.DataFrame:
    """Load ICU charted vitals/ventilator data.  Filters to VITAL_ITEM_IDS."""
    if vital_ids is None:
        vital_ids = VITAL_ITEM_IDS
    df = _read(MIMIC_IV_ICU_DIR, "chartevents.csv.gz")
    ids = list(vital_ids.values())
    df = df[df["itemid"].isin(ids)][
        ["subject_id", "stay_id", "itemid", "charttime", "valuenum"]
    ]
    # Reverse map itemid → name
    id2name = {v: k for k, v in vital_ids.items()}
    df["feature_name"] = df["itemid"].map(id2name)
    return df.drop(columns=["itemid"])


# ---------------------------------------------------------------------------
# 2. Label generation
# ---------------------------------------------------------------------------

def assign_disease_label(diagnoses_df: pd.DataFrame) -> pd.DataFrame:
    """
    Map ICD codes to one of the 5 respiratory disease classes.
    Priority: COPD > Pneumonia > Pulmonary Fibrosis > Pleural Effusion > Normal
    """
    records = []
    for subject_id, grp in diagnoses_df.groupby("subject_id"):
        icd9  = grp[grp["icd_version"] == 9]["icd_code"].tolist()
        icd10 = grp[grp["icd_version"] == 10]["icd_code"].tolist()
        all_codes = [str(c) for c in (icd9 + icd10)]

        label = "Normal"
        for disease, codes in DISEASE_ICD_CODES.items():
            for code in all_codes:
                if any(code.startswith(c) for c in codes):
                    label = disease
                    break
            if label != "Normal":
                break
        records.append({"subject_id": subject_id, "disease_label": label})

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 3. Feature aggregation (tabular)
# ---------------------------------------------------------------------------

def _aggregate_numeric(df: pd.DataFrame, id_col: str, value_col: str, feature_prefix: str) -> pd.DataFrame:
    """Compute mean/min/max/std/last per subject for a numeric column."""
    agg = df.groupby(id_col)[value_col].agg(["mean", "min", "max", "std"])
    agg.columns = [f"{feature_prefix}_{fn}" for fn in ["mean", "min", "max", "std"]]

    # last value
    last = df.sort_values("charttime" if "charttime" in df.columns else id_col)
    last_val = last.groupby(id_col)[value_col].last().rename(f"{feature_prefix}_last")
    return agg.join(last_val, how="left")


def aggregate_lab_features(labevents_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot and aggregate lab events into one row per subject."""
    all_ids = {**ABG_ITEM_IDS, **CBC_ITEM_IDS, **BMP_ITEM_IDS, **MARKER_ITEM_IDS}
    id2name = {v: k for k, v in all_ids.items()}

    df = labevents_df[labevents_df["itemid"].isin(all_ids.values())].copy()
    df["feature_name"] = df["itemid"].map(id2name)
    df["valuenum"] = pd.to_numeric(df["valuenum"], errors="coerce")
    df = df.dropna(subset=["valuenum"])

    frames = []
    for feat_name, grp in tqdm(df.groupby("feature_name"), desc="Aggregating labs", leave=False):
        agg = _aggregate_numeric(grp, "subject_id", "valuenum", feat_name)
        frames.append(agg)

    if not frames:
        return pd.DataFrame()
    result = pd.concat(frames, axis=1).reset_index()
    result = result.rename(columns={"index": "subject_id"})
    return result


def aggregate_vital_features(chartevents_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate ICU chartevents vitals into one row per subject."""
    df = chartevents_df.copy()
    df["valuenum"] = pd.to_numeric(df["valuenum"], errors="coerce")
    df = df.dropna(subset=["valuenum"])

    frames = []
    for feat_name, grp in tqdm(df.groupby("feature_name"), desc="Aggregating vitals", leave=False):
        agg = _aggregate_numeric(grp, "subject_id", "valuenum", feat_name)
        frames.append(agg)

    if not frames:
        return pd.DataFrame()
    result = pd.concat(frames, axis=1).reset_index()
    result = result.rename(columns={"index": "subject_id"})
    return result


# ---------------------------------------------------------------------------
# 4. Build master table
# ---------------------------------------------------------------------------

def build_patient_table(save_path: Path | None = None) -> pd.DataFrame:
    """
    Merge all MIMIC-IV tables into a single patient-level DataFrame.

    Returns
    -------
    pd.DataFrame  with one row per patient, disease label, demographics,
                  aggregated lab features, and aggregated vital features.
    """
    patients    = load_patients()
    admissions  = load_admissions()
    diagnoses   = load_diagnoses()
    labevents   = load_labevents()
    omr         = load_omr()
    icustays    = load_icustays()
    chartevents = load_chartevents()

    labels = assign_disease_label(diagnoses)

    # Aggregate tabular features
    lab_feats   = aggregate_lab_features(labevents)
    vital_feats = aggregate_vital_features(chartevents)

    # ICU stay summary per subject
    icu_summary = (
        icustays.groupby("subject_id")
        .agg(
            icu_stays=("stay_id", "count"),
            icu_los_total=("los", "sum"),
            icu_los_max=("los", "max"),
        )
        .reset_index()
    )

    # Merge step by step
    master = patients.merge(admissions, on="subject_id", how="left")
    master = master.merge(labels,       on="subject_id", how="left")
    master = master.merge(omr,          on="subject_id", how="left")
    master = master.merge(icu_summary,  on="subject_id", how="left")

    if not lab_feats.empty:
        master = master.merge(lab_feats, on="subject_id", how="left")
    if not vital_feats.empty:
        master = master.merge(vital_feats, on="subject_id", how="left")

    # Fill missing disease label with "Normal"
    master["disease_label"] = master["disease_label"].fillna("Normal")

    # Label encode disease
    label_map = {lbl: i for i, lbl in enumerate(DISEASE_LABELS)}
    master["disease_label_idx"] = master["disease_label"].map(label_map)

    logger.info(f"Master table shape: {master.shape}")
    logger.info(f"Disease distribution:\n{master['disease_label'].value_counts()}")

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        master.to_csv(save_path, index=False)
        logger.info(f"Saved master table → {save_path}")

    return master


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from config import PROCESSED_DIR
    out = PROCESSED_DIR / "patient_master.csv"
    df = build_patient_table(save_path=out)
    print(df[["subject_id", "gender", "anchor_age", "disease_label", "disease_label_idx"]].head(10))

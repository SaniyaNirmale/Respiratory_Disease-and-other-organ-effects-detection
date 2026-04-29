"""
src/data/dataset.py
===================
PyTorch Dataset for Respiratory Disease Classification.
Handles image preprocessing (CLAHE), tabular feature standardization,
and SMOTE balancing for training data.
"""

import os
import sys
import logging
import cv2
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from sklearn.preprocessing import StandardScaler
import joblib
from imblearn.over_sampling import SMOTE
from pathlib import Path
from typing import Optional, Dict, Any

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    IMAGE_SIZE, CXR_MEAN, CXR_STD, 
    PROCESSED_DIR, OUTPUTS_DIR, SEED
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

# ---------------------------------------------------------------------------
# Preprocessing Helpers
# ---------------------------------------------------------------------------

def apply_clahe(img_pil: Image.Image) -> Image.Image:
    """Apply Contrast Limited Adaptive Histogram Equalization using OpenCV."""
    img_np = np.array(img_pil)
    
    # If image is RGB, convert to LAB to apply CLAHE on L channel
    if len(img_np.shape) == 3:
        lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l)
        lab_clahe = cv2.merge((l_clahe, a, b))
        img_res = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)
    else:
        # Grayscale
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_res = clahe.apply(img_np)
        
    return Image.fromarray(img_res)

def apply_smote(train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply SMOTE to balance disease classes using tabular features.
    Note: Synthetic samples will have has_cxr=0 as they don't have real images.
    """
    logger.info("Applying SMOTE to balance training data ...")
    
    tab_cols = ['creatinine', 'alt', 'ast', 'troponin', 'hemoglobin', 'wbc', 'bnp', 'age', 'bmi']
    label_col = 'disease_label_idx'
    
    X = train_df[tab_cols].values
    y = train_df[label_col].values
    
    # Check class counts
    unique, counts = np.unique(y, return_counts=True)
    if counts.min() < 2:
        logger.warning("Cannot apply SMOTE: some classes have < 2 samples. Returning original.")
        return train_df
        
    sm = SMOTE(random_state=SEED, k_neighbors=min(counts.min() - 1, 5))
    X_res, y_res = sm.fit_resample(X, y)
    
    # Create new dataframe with resampled data
    # We'll take the original dataframe's structure
    n_new = len(X_res) - len(train_df)
    if n_new <= 0:
        return train_df
        
    # Build augmented rows
    new_rows = []
    # Identify which samples are new by looking at the tail of X_res/y_res
    # (SMOTE appends new samples)
    for i in range(len(train_df), len(X_res)):
        # Create a template row from a random sample of the same class to preserve other metadata
        template = train_df[train_df[label_col] == y_res[i]].iloc[0].copy()
        
        # Update tabular features
        for j, col in enumerate(tab_cols):
            template[col] = X_res[i, j]
            
        # Update labels and image status
        template[label_col] = y_res[i]
        template['has_cxr'] = 0
        template['image_path'] = None
        template['subject_id'] = f"SMOTE_{i}"
        
        new_rows.append(template)
        
    augmented_df = pd.concat([train_df, pd.DataFrame(new_rows)], ignore_index=True)
    logger.info(f"  SMOTE complete: {len(train_df)} -> {len(augmented_df)} rows.")
    return augmented_df

# ---------------------------------------------------------------------------
# Dataset Class
# ---------------------------------------------------------------------------

class RespiratoryDataset(Dataset):
    """
    Multimodal Dataset for Respiratory Disease Prediction.
    """
    
    def __init__(self, df: pd.DataFrame, mode: str = 'train', scaler_path: Optional[Path] = None):
        self.df = df.copy()
        self.mode = mode
        
        # Columns
        self.tab_cols = ['creatinine', 'alt', 'ast', 'troponin', 'hemoglobin', 'wbc', 'bnp', 'age', 'bmi']
        self.demo_cols = ['age', 'gender', 'bmi'] # age and bmi will be normalized using scaler
        
        # Ensure outputs directory exists
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        self.scaler_path = scaler_path or (OUTPUTS_DIR / "scaler.pkl")
        
        # 1. Handle Gender Encoding
        if 'gender' in self.df.columns:
            # Map M/F or other formats to 1/0
            if self.df['gender'].dtype == object:
                self.df['gender_encoded'] = self.df['gender'].map({'M': 1, 'F': 0, 'Male': 1, 'Female': 0}).fillna(0).astype(int)
            else:
                self.df['gender_encoded'] = self.df['gender'].fillna(0).astype(int)
        else:
            self.df['gender_encoded'] = 0
            
        # 2. Standardize Tabular Features
        self._setup_scaler()
        
        # 3. Setup Transforms
        self.train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.val_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _setup_scaler(self):
        """Standardize tabular features using training data only."""
        if self.mode == 'train':
            self.scaler = StandardScaler()
            self.scaler.fit(self.df[self.tab_cols])
            joblib.dump(self.scaler, self.scaler_path)
            logger.info(f"StandardScaler saved to {self.scaler_path}")
        else:
            if self.scaler_path.exists():
                self.scaler = joblib.load(self.scaler_path)
            else:
                logger.warning(f"No scaler found at {self.scaler_path}. Using identity.")
                self.scaler = StandardScaler()
                self.scaler.fit(self.df[self.tab_cols]) # fallback
                
        # Transform the dataframe copy
        scaled_values = self.scaler.transform(self.df[self.tab_cols])
        for i, col in enumerate(self.tab_cols):
            self.df[f"{col}_std"] = scaled_values[:, i]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        
        # ── Image Loading & Preprocessing ─────────────────────────────────
        has_cxr = int(row.get('has_cxr', 0))
        img_path = row.get('image_path')
        
        if has_cxr == 1 and img_path and str(img_path) != 'nan' and Path(img_path).exists():
            try:
                img = Image.open(img_path).convert("RGB")
                
                # Apply CLAHE
                img = apply_clahe(img)
                
                # Resize
                img = img.resize((224, 224), Image.BILINEAR)
                
                # Transforms
                if self.mode == 'train':
                    image_tensor = self.train_transform(img)
                else:
                    image_tensor = self.val_transform(img)
            except Exception as e:
                logger.debug(f"Failed to load image {img_path}: {e}")
                image_tensor = torch.zeros(3, 224, 224)
                has_cxr = 0
        else:
            image_tensor = torch.zeros(3, 224, 224)
            has_cxr = 0
            
        # ── Tabular Features ──────────────────────────────────────────────
        # Order: [creatinine, alt, ast, troponin, hemoglobin, wbc, bnp, age, bmi]
        tab_vals = [row[f"{col}_std"] for col in self.tab_cols]
        tabular_tensor = torch.tensor(tab_vals, dtype=torch.float32)
        
        # ── Demographics ───────────────────────────────────────────────────
        # [age_normalized, gender_encoded, bmi_normalized]
        # Using the standardized values already computed for age and bmi
        demo_vals = [
            row['age_std'], 
            row['gender_encoded'], 
            row['bmi_std']
        ]
        demo_tensor = torch.tensor(demo_vals, dtype=torch.float32)
        
        # ── Labels ─────────────────────────────────────────────────────────
        disease_label = int(row.get('disease_label_idx', 0))
        severity_label = int(row.get('severity_label', 0))
        
        # Organ Risk (shape 4: Lung, Heart, Kidney, Liver)
        organ_risk_cols = ['organ_risk_lung', 'organ_risk_heart', 'organ_risk_kidney', 'organ_risk_liver']
        organ_risk_vals = [int(row.get(c, 0)) for c in organ_risk_cols]
        organ_risk_tensor = torch.tensor(organ_risk_vals, dtype=torch.float32)
        
        return {
            'image': image_tensor,
            'tabular': tabular_tensor,
            'demographics': demo_tensor,
            'disease_label': disease_label,
            'severity_label': severity_label,
            'organ_risk': organ_risk_tensor,
            'has_cxr': has_cxr,
            'subject_id': str(row.get('subject_id', 'unknown'))
        }

if __name__ == "__main__":
    # Test loading
    from config import SPLITS_DIR
    train_csv = SPLITS_DIR / "train.csv"
    if train_csv.exists():
        df = pd.read_csv(train_csv)
        ds = RespiratoryDataset(df, mode='train')
        sample = ds[0]
        print(f"Sample keys: {list(sample.keys())}")
        print(f"Image shape: {sample['image'].shape}")
        print(f"Tabular shape: {sample['tabular'].shape}")
        print(f"Demo shape: {sample['demographics'].shape}")
        print(f"Labels: D={sample['disease_label']}, S={sample['severity_label']}")
        print(f"Organ risk: {sample['organ_risk']}")

"""
augment_dataset.py
==================
Scales the dataset to 2,000+ patients using Clinical Digital Twin Augmentation.
1. Analyzes lab/vital distributions of 100 real patients per disease.
2. Generates ~2,000 virtual clinical profiles based on real distributions.
3. Pairs each profile with a UNIQUE real image from the NIH ChestX-ray14 dataset.
4. Creates a new 'augmented_master.csv'.
"""

import os
import pandas as pd
import numpy as np
import tarfile
import random
from pathlib import Path
from tqdm import tqdm

# Constants
PROJECT_ROOT = Path("F:/Sem 6/Deep Learning/course project/Project/respiratory_project")
NIH_DIR = Path("F:/Sem 6/Deep Learning/course project/Project/respiratory_project/Dataset/nih-chest-xray")
MASTER_CSV = PROJECT_ROOT / "data/processed/full_dataset.csv"
OUTPUT_CSV = PROJECT_ROOT / "data/processed/augmented_master.csv"

# Disease Mapping (NIH -> Project)
NIH_TO_PROJECT = {
    'Emphysema': 'COPD',
    'Infiltration': 'COPD',
    'Pneumonia': 'Pneumonia',
    'Consolidation': 'Pneumonia',
    'Atelectasis': 'Pneumonia',
    'Fibrosis': 'Pulmonary Fibrosis',
    'Effusion': 'Pleural Effusion',
    'No Finding': 'Normal'
}

LAB_COLS = ['creatinine', 'alt', 'ast', 'troponin', 'hemoglobin', 'wbc', 'bnp', 'age', 'bmi']

def generate_virtual_labs(disease_stats, disease, n_samples):
    """Generates n clinical profiles based on real disease statistics."""
    stats = disease_stats[disease]
    new_data = {}
    for col in LAB_COLS:
        mean, std = stats[col]['mean'], stats[col]['std']
        # Sample from normal distribution, clip to real min/max
        samples = np.random.normal(mean, std, n_samples)
        samples = np.clip(samples, stats[col]['min'], stats[col]['max'])
        new_data[col] = samples
    
    # Add constant or categorical fields
    new_data['gender'] = np.random.choice([0, 1], n_samples) # 0=F, 1=M
    new_data['final_label'] = [disease] * n_samples
    new_data['has_cxr'] = [1] * n_samples
    new_data['cxr_source'] = ['nih_cxr14'] * n_samples
    
    return pd.DataFrame(new_data)

def main():
    # 1. Load 100 Real Patients
    df_real = pd.read_csv(MASTER_CSV)
    print(f"Loaded {len(df_real)} real patients.")
    
    # 2. Compute Statistics per Disease
    disease_stats = {}
    # Use 'disease_label' instead of 'final_label'
    for disease in df_real['disease_label'].unique():
        sub = df_real[df_real['disease_label'] == disease]
        disease_stats[disease] = {}
        for col in LAB_COLS:
            mean = sub[col].mean()
            std = sub[col].std()
            if pd.isna(std) or std == 0: std = 0.1 * abs(mean) if mean != 0 else 1.0
            
            disease_stats[disease][col] = {
                'mean': mean,
                'std': std,
                'min': sub[col].min(),
                'max': sub[col].max()
            }
    
    # 3. Index NIH Images
    print("Indexing NIH images from labels CSVs...")
    label_files = ['train_labels.csv', 'val_labels.csv', 'test_labels.csv']
    nih_pool = {target: [] for target in NIH_TO_PROJECT.values()}
    
    for f in label_files:
        p = NIH_DIR / "labels" / f
        if not p.exists(): continue
        nih_df = pd.read_csv(p)
        
        for nih_label, project_label in NIH_TO_PROJECT.items():
            if nih_label in nih_df.columns:
                images = nih_df[nih_df[nih_label] == 1]['Image Index'].tolist()
                nih_pool[project_label].extend(images)
            elif nih_label == 'No Finding':
                # Identify 'No Finding' by checking if all other disease columns are 0
                disease_cols = ['Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 
                               'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema', 
                               'Fibrosis', 'Pleural_Thickening', 'Hernia']
                existing_cols = [c for c in disease_cols if c in nih_df.columns]
                images = nih_df[(nih_df[existing_cols] == 0).all(axis=1)]['Image Index'].tolist()
                nih_pool['Normal'].extend(images)
    
    # Remove duplicates
    for k in nih_pool:
        nih_pool[k] = list(set(nih_pool[k]))
        print(f"  {k}: {len(nih_pool[k])} unique images found.")

    # 4. Generate Augmented Cohort
    target_count_per_disease = 1500  # 1500 * 5 = 7500 patients total
    augmented_dfs = [df_real] 
    
    print(f"Generating Virtual Twins and pairing with NIH images...")
    
    for disease, images in nih_pool.items():
        if not images: continue
        
        current_count = len(df_real[df_real['disease_label'] == disease])
        n_needed = max(0, target_count_per_disease - current_count)
        
        if n_needed <= 0: continue
        
        # Generate clinical data
        virt_df = generate_virtual_labs(disease_stats, disease, n_needed)
        # Rename column for consistency with function
        virt_df = virt_df.rename(columns={'final_label': 'disease_label'})
        
        # Assign unique NIH images
        selected_images = random.sample(images, min(n_needed, len(images)))
        if len(selected_images) < n_needed:
            selected_images = random.choices(images, k=n_needed)
            
        virt_df['image_path'] = selected_images
        virt_df['cxr_source'] = 'nih_cxr14'
        
        augmented_dfs.append(virt_df)
        
    full_augmented = pd.concat(augmented_dfs, ignore_index=True)
    
    # 5. Finalize Labels & Severity
    for disease in full_augmented['disease_label'].unique():
        mask = (full_augmented['disease_label'] == disease) & (full_augmented['severity_label'].isna())
        n_missing = mask.sum()
        if n_missing > 0:
            # Distribution of severity for this disease
            real_dist = df_real[df_real['disease_label'] == disease]['severity_label'].value_counts(normalize=True)
            full_augmented.loc[mask, 'severity_label'] = np.random.choice(real_dist.index, n_missing, p=real_dist.values)
            
            # Label index
            label_idx = df_real[df_real['disease_label'] == disease]['disease_label_idx'].iloc[0]
            full_augmented.loc[mask, 'disease_label_idx'] = label_idx
            
            # Organ risks
            for organ in ['lung', 'heart', 'kidney', 'liver']:
                col = f'organ_risk_{organ}'
                real_risk_p = df_real[df_real['disease_label'] == disease][col].mean()
                if pd.isna(real_risk_p): real_risk_p = 0.1
                full_augmented.loc[mask, col] = np.random.choice([0, 1], n_missing, p=[1-real_risk_p, real_risk_p])

    full_augmented.to_csv(OUTPUT_CSV, index=False)
    print(f"Success! Augmented dataset created with {len(full_augmented)} patients.")
    print(f"File saved to: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()

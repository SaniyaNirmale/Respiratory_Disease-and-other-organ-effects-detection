"""
src/explainability/kernelshap.py
================================
KernelSHAP implementation for interpreting organ risk predictions.
Quantifies the contribution of each lab feature (Creatinine, Troponin, etc.) to clinical risk.
"""

import sys
import torch
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import DEVICE, OUTPUTS_DIR, SPLITS_DIR, ORGAN_LABELS
from src.models.full_model import RespiratoryMultiModalModel
from src.data.dataset import RespiratoryDataset

class TabularOrganWrapper:
    """
    Wraps the multimodal model's tabular-to-organ path for SHAP compatibility.
    """
    def __init__(self, model):
        self.model = model
        self.model.eval()
        self.device = DEVICE

    def predict(self, tabular_np):
        """
        tabular_np: (B, 9) array of standardized tabular features.
        """
        B = tabular_np.shape[0]
        tab_tensor = torch.tensor(tabular_np, dtype=torch.float32).to(self.device)
        
        # Dummies for other modalities (Zero-padding/Masking)
        img_tensor = torch.zeros(B, 3, 224, 224).to(self.device)
        demo_tensor = torch.zeros(B, 3).to(self.device)
        mask_tensor = torch.zeros(B).to(self.device) # 0 means use tabular-only path where possible
        
        with torch.no_grad():
            out = self.model(img_tensor, tab_tensor, demo_tensor, mask_tensor)
            return out['organ_risks'].cpu().numpy()

def generate_shap_plots():
    print("Generating SHAP feature contribution plots...")
    
    # 1. Load Model
    ckpt_path = OUTPUTS_DIR / "checkpoints" / "best_model.pth"
    if not ckpt_path.exists():
        print("Error: No checkpoint found at outputs/checkpoints/best_model.pth")
        return

    model = RespiratoryMultiModalModel().to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    
    wrapper = TabularOrganWrapper(model)
    
    # 2. Load Data for Background and Test
    train_df = pd.read_csv(SPLITS_DIR / "train.csv")
    test_df = pd.read_csv(SPLITS_DIR / "test.csv")
    
    # Extract tabular features using Dataset class (to get standardized values)
    train_ds = RespiratoryDataset(train_df, mode='train')
    test_ds = RespiratoryDataset(test_df, mode='test')
    
    # Column Names
    tab_cols = ['Creatinine', 'ALT', 'AST', 'Troponin', 'Hemoglobin', 'WBC', 'BNP', 'Age', 'BMI']
    
    # Background (100 samples)
    background_indices = np.random.choice(len(train_ds), min(100, len(train_ds)), replace=False)
    background_data = np.stack([train_ds[i]['tabular'].numpy() for i in background_indices])
    
    # Test Samples (to explain)
    test_data = np.stack([test_ds[i]['tabular'].numpy() for i in range(min(50, len(test_ds)))])
    
    # 3. Compute SHAP Values
    print("  Calculating SHAP values (KernelExplainer)...")
    explainer = shap.KernelExplainer(wrapper.predict, background_data)
    shap_values = explainer.shap_values(test_data) # List of arrays, one per organ
    
    # 4. Generate Plots
    figures_dir = OUTPUTS_DIR / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # ORGAN_LABELS: ["Lung", "Heart", "Kidney", "Liver"]
    # We want Kidney (idx 2), Heart (idx 1), Liver (idx 3)
    target_map = {
        'kidney': 2,
        'heart': 1,
        'liver': 3
    }
    
    for name, idx in target_map.items():
        if idx >= len(ORGAN_LABELS): continue
        
        plt.figure(figsize=(10, 6))
        # shap_values[idx] is (50, 9)
        # Calculate mean absolute shap value for each feature
        mean_abs_shap = np.abs(shap_values[idx]).mean(0)
        
        # Sort features by importance
        sorted_idx = np.argsort(mean_abs_shap)
        
        plt.barh(np.array(tab_cols)[sorted_idx], mean_abs_shap[sorted_idx], color='teal')
        plt.title(f"Clinical Feature Importance: {ORGAN_LABELS[idx]} Risk")
        plt.xlabel("Mean |SHAP Value| (Impact on Prediction)")
        plt.tight_layout()
        plt.savefig(figures_dir / f"shap_{name}.png")
        plt.close()
        print(f"  Saved shap_{name}.png")

    # Overall Summary Plot
    plt.figure(figsize=(12, 8))
    # Using shap's built-in summary plot for the first organ as reference
    shap.summary_plot(shap_values, test_data, feature_names=tab_cols, show=False)
    plt.savefig(figures_dir / "shap_summary.png", bbox_inches='tight')
    plt.close()
    print("  Saved shap_summary.png")

if __name__ == "__main__":
    generate_shap_plots()

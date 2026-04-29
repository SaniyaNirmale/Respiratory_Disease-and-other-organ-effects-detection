"""
src/inference/pipeline.py
=========================
Unified inference engine for the Respiratory Digital Human Twin.
Transforms raw multimodal data into clinical insights.
"""

import sys
import torch
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Dict, Any, List
from PIL import Image
from torchvision import transforms

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import DEVICE, DISEASE_LABELS, SEVERITY_LABELS, ORGAN_LABELS
from src.models.full_model import RespiratoryMultiModalModel
from src.data.dataset import apply_clahe
from src.inference.xai import GradCAM, overlay_heatmap

class RespiratoryTwinInference:
    """
    Multimodal Inference Engine with Explainability.
    """
    def __init__(self, model_path, scaler_path):
        self.device = DEVICE
        
        # 1. Load Scaler
        self.scaler = joblib.load(scaler_path)
        
        # 2. Load Model
        self.model = RespiratoryMultiModalModel().to(self.device)
        ckpt = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.eval()
        
        # 3. Setup Grad-CAM
        # Targeted at the last residual layer of the image encoder
        target_layer = self.model.image_encoder.backbone.layer4[-1]
        self.grad_cam = GradCAM(self.model, target_layer)
        
        # 4. Preprocessing
        self.img_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict(self, image_path, lab_values: Dict[str, float], demographics: Dict[str, Any]):
        """
        Run full inference on a single patient case.
        lab_values: dict with keys [creatinine, alt, ast, troponin, hemoglobin, wbc, bnp, age, bmi]
        demographics: dict with keys [age, gender, bmi]
        """
        # --- Preprocess Tabular ---
        tab_cols = ['creatinine', 'alt', 'ast', 'troponin', 'hemoglobin', 'wbc', 'bnp', 'age', 'bmi']
        tab_arr = np.array([[lab_values[c] for c in tab_cols]])
        tab_std = self.scaler.transform(tab_arr)
        tab_tensor = torch.tensor(tab_std, dtype=torch.float32).to(self.device)
        
        # --- Preprocess Demographics ---
        gender_encoded = 1 if demographics['gender'].lower() in ['m', 'male'] else 0
        # Normalize age and bmi using the same scaler (assuming they are in the tab_cols list too)
        # Note: In our dataset, age and bmi are duplicated in tab_cols for standardization
        demo_arr = np.array([[demographics['age'], gender_encoded, demographics['bmi']]])
        # Extract age/bmi normalized from tab_std
        age_std = tab_std[0, tab_cols.index('age')]
        bmi_std = tab_std[0, tab_cols.index('bmi')]
        demo_tensor = torch.tensor([[age_std, gender_encoded, bmi_std]], dtype=torch.float32).to(self.device)
        
        # --- Preprocess Image ---
        has_cxr = 0
        img_tensor = torch.zeros(1, 3, 224, 224).to(self.device)
        if image_path and Path(image_path).exists():
            img = Image.open(image_path).convert("RGB")
            img = apply_clahe(img)
            img_tensor = self.img_transform(img).unsqueeze(0).to(self.device)
            has_cxr = 1
        
        mask_tensor = torch.tensor([has_cxr]).to(self.device)
        
        # --- Inference ---
        with torch.enable_grad(): # Needed for Grad-CAM
            out = self.model(img_tensor, tab_tensor, demo_tensor, mask_tensor)
            
        # Extract Results
        disease_probs = torch.softmax(out['disease_logits'], dim=1).detach().cpu().numpy()[0]
        disease_idx = np.argmax(disease_probs)
        disease_pred = DISEASE_LABELS[disease_idx]
        
        severity_idx = torch.argmax(out['severity_logits'], dim=1).item()
        severity_pred = SEVERITY_LABELS[severity_idx]
        
        organ_risks = out['organ_risks'].detach().cpu().numpy()[0]
        organ_dict = {ORGAN_LABELS[i]: float(organ_risks[i]) for i in range(len(ORGAN_LABELS))}
        
        # --- Explainability ---
        report = {
            'prediction': {
                'disease': disease_pred,
                'confidence': float(disease_probs[disease_idx]),
                'severity': severity_pred,
                'organ_risks': organ_dict,
                'all_probabilities': {DISEASE_LABELS[i]: float(disease_probs[i]) for i in range(len(DISEASE_LABELS))}
            }
        }
        
        if has_cxr:
            heatmap, _ = self.grad_cam.generate_heatmap(img_tensor, tab_tensor, demo_tensor, mask_tensor, class_idx=disease_idx)
            overlaid = overlay_heatmap(image_path, heatmap)
            report['visual_explanation'] = overlaid # CV2 image
            
        return report

if __name__ == "__main__":
    # Example usage (would requires trained files)
    # pipe = RespiratoryTwinInference("outputs/checkpoints/best_model.pth", "outputs/scaler.pkl")
    pass

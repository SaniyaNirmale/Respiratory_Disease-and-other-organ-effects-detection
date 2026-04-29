"""
src/explainability/gradcam.py
=============================
Gradient-weighted Class Activation Mapping (Grad-CAM) for CXR interpretation.
Targets the final residual block of the vision encoder to visualize model focus.
"""

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from torchvision import transforms

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import DEVICE, DISEASE_LABELS, OUTPUTS_DIR, SPLITS_DIR
from src.models.full_model import RespiratoryMultiModalModel
from src.data.dataset import RespiratoryDataset, apply_clahe

class GradCAM:
    """
    Grad-CAM for ModifiedResNet50.
    """
    def __init__(self, model):
        self.model = model
        self.target_layer = self.model.image_encoder.backbone.layer4
        self.gradients = None
        self.activations = None
        self.handlers = []
        self._hook_layers()

    def _hook_layers(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        # Register hooks
        self.handlers.append(self.target_layer.register_forward_hook(forward_hook))
        self.handlers.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for handle in self.handlers:
            handle.remove()

    def generate_heatmap(self, batch, class_idx=None):
        """
        Generate L^c = ReLU(sum_k alpha_k^c * A^k)
        """
        self.model.zero_grad()
        
        images = batch['image'].to(DEVICE)
        tabular = batch['tabular'].to(DEVICE)
        demo = batch['demographics'].to(DEVICE)
        mask = batch['has_cxr'].to(DEVICE)
        
        # Enable gradients for backward pass
        with torch.set_grad_enabled(True):
            output = self.model(images, tabular, demo, mask)
            logits = output['disease_logits']
            
            if class_idx is None:
                class_idx = torch.argmax(logits, dim=1).item()
            
            target_score = logits[0, class_idx]
            target_score.backward()

        # 1. Compute alpha_k^c = (1/Z) * sum_ij(d y^c / d A_ij^k) (Global Average Pooling of Gradients)
        alpha = torch.mean(self.gradients, dim=[2, 3], keepdim=True) # (1, C, 1, 1)
        
        # 2. Compute L^c = ReLU(sum_k alpha_k^c * A^k)
        # Weighted combination of activation maps
        heatmap = torch.sum(alpha * self.activations, dim=1).squeeze() # (H, W)
        heatmap = F.relu(heatmap)
        
        # Normalize
        heatmap_np = heatmap.detach().cpu().numpy()
        if np.max(heatmap_np) > 0:
            heatmap_np = heatmap_np / np.max(heatmap_np)
            
        # 3. Upsample to 224x224
        heatmap_resized = cv2.resize(heatmap_np, (224, 224))
        
        return heatmap_resized, class_idx

def generate_gradcam_examples():
    """
    Select one sample per class from test set and save overlays.
    """
    print("Generating Grad-CAM examples for all disease classes...")
    
    # 1. Load Model
    ckpt_path = OUTPUTS_DIR / "checkpoints" / "best_model.pth"
    if not ckpt_path.exists():
        print("Error: No checkpoint found at outputs/checkpoints/best_model.pth")
        return

    model = RespiratoryMultiModalModel().to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    
    grad_cam = GradCAM(model)
    
    # 2. Load Test Data
    test_df = pd.read_csv(SPLITS_DIR / "test.csv")
    
    # Preprocessing for overlay
    inv_normalize = transforms.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        std=[1/0.229, 1/0.224, 1/0.225]
    )

    figures_dir = OUTPUTS_DIR / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    for idx, disease in enumerate(DISEASE_LABELS):
        # Find a sample from this class that has an image
        sample_df = test_df[(test_df['disease_label'] == disease) & (test_df['has_cxr'] == 1)]
        if sample_df.empty:
            print(f"Skipping {disease}: No samples with images found in test set.")
            continue
            
        row = sample_df.iloc[0]
        ds = RespiratoryDataset(sample_df, mode='test')
        batch = ds[0]
        # Make batch-like
        batch = {k: torch.tensor(v).unsqueeze(0) if not isinstance(v, str) else v for k, v in batch.items()}
        
        heatmap, pred_idx = grad_cam.generate_heatmap(batch, class_idx=idx)
        
        # Prepare original image for overlay
        img_tensor = batch['image'][0]
        img_unnorm = inv_normalize(img_tensor).permute(1, 2, 0).cpu().numpy()
        img_unnorm = np.clip(img_unnorm, 0, 1)
        img_unnorm = np.uint8(255 * img_unnorm)
        
        # Colorize Heatmap
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        
        # Overlay
        alpha = 0.4
        overlay = cv2.addWeighted(img_unnorm, 1 - alpha, heatmap_color, alpha, 0)
        
        # Plot
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.imshow(img_unnorm)
        plt.title(f"Original CXR ({disease})")
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.imshow(overlay)
        plt.title(f"Grad-CAM Focus Area")
        plt.axis('off')
        
        save_name = f"gradcam_{disease.replace(' ', '_').lower()}.png"
        plt.savefig(figures_dir / save_name, bbox_inches='tight', dpi=150)
        plt.close()
        print(f"  Saved {save_name}")

    grad_cam.remove_hooks()

if __name__ == "__main__":
    generate_gradcam_examples()

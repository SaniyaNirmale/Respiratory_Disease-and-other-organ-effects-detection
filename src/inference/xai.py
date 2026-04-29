"""
src/inference/xai.py
====================
Explainable AI (XAI) tools for the Respiratory Digital Human Twin.
Includes:
- Grad-CAM (Gradient-weighted Class Activation Mapping) for CXR images.
- SHAP (SHapley Additive exPlanations) for clinical tabular data.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt

class GradCAM:
    """
    Grad-CAM implementation for ModifiedResNet50 vision backbone.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_layers()

    def hook_layers(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_heatmap(self, img_tensor, tab_tensor=None, demo_tensor=None, mask_tensor=None, class_idx=None):
        """
        Generate heatmap for a specific class index.
        """
        self.model.zero_grad()
        
        # If no multimodal context provided, use dummies
        if tab_tensor is None: tab_tensor = torch.zeros(1, 9).to(img_tensor.device)
        if demo_tensor is None: demo_tensor = torch.zeros(1, 3).to(img_tensor.device)
        if mask_tensor is None: mask_tensor = torch.ones(1).to(img_tensor.device)
        
        # Enable gradients for the heatmap calculation
        with torch.set_grad_enabled(True):
            output = self.model(img_tensor, tab_tensor, demo_tensor, mask_tensor)
            logits = output['disease_logits']
            
            if class_idx is None:
                class_idx = torch.argmax(logits, dim=1).item()
            
            loss = logits[0, class_idx]
            loss.backward()

        # Weight the channels by the corresponding gradients
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        for i in range(self.activations.shape[1]):
            self.activations[:, i, :, :] *= pooled_gradients[i]
            
        heatmap = torch.mean(self.activations, dim=1).squeeze()
        heatmap = F.relu(heatmap)
        
        # Normalize
        heatmap /= (torch.max(heatmap) + 1e-8)
        return heatmap.detach().cpu().numpy(), class_idx

def overlay_heatmap(img_path, heatmap, alpha=0.5, colormap=cv2.COLORMAP_JET):
    """
    Overlay Grad-CAM heatmap on the original image.
    """
    img = cv2.imread(str(img_path))
    img = cv2.resize(img, (224, 224))
    
    heatmap = cv2.resize(heatmap, (224, 224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, colormap)
    
    overlaid = cv2.addWeighted(img, 1 - alpha, heatmap, alpha, 0)
    return overlaid

# ---------------------------------------------------------------------------
# SHAP Integration (Placeholder - requires 'shap' library)
# ---------------------------------------------------------------------------

def explain_tabular(model, background_data, test_sample, feature_names):
    """
    Explain tabular predictions using KernelSHAP.
    """
    import shap
    
    # Define a wrapper for the model's tabular path
    def predict_tabular(x):
        x_tensor = torch.tensor(x, dtype=torch.float32).to(next(model.parameters()).device)
        with torch.no_grad():
            # Dummy image and demo
            img = torch.zeros(x.shape[0], 3, 224, 224).to(x_tensor.device)
            demo = torch.zeros(x.shape[0], 3).to(x_tensor.device)
            mask = torch.zeros(x.shape[0]).to(x_tensor.device)
            out = model(img, x_tensor, demo, mask)
            return out['disease_logits'].cpu().numpy()

    explainer = shap.KernelExplainer(predict_tabular, background_data)
    shap_values = explainer.shap_values(test_sample)
    
    return shap_values
